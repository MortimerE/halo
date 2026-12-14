'use strict';

/**
 * Live Mineflayer <-> Action-Layer Proxy Bridge Adapter (Node 20/22 stdlib + visual_sampler.js).
 *
 * Bridges a Mineflayer bot (or local simulated world for offline/smoke checks) to
 * `proxy.py` (`/v1/chat/completions`) using the exact ObservationFrame multi-round schema:
 *   [system, user_1, assistant_1, ..., user_now] -> single JSON model action -> Mineflayer skill.
 */

const http = require('http');
const https = require('https');
const { randomUUID } = require('crypto');
const { EventEmitter } = require('events');
const { URL } = require('url');
const { VisuospatialSampler, classifyEntity } = require('./visual_sampler.js');
const ACTION_CONTRACT = 'panels-v10';
const PLAY_VERSION = 'play-v1';
const CHEST_NAMES = new Set(['shared_chest','chest','vault','store','stores','store_chest',
  'outpost_chest','dock_chest','vault_chest','camp_chest']);

const ACTION_TYPES = [
  'gather',
  'craft',
  'smelt',
  'give_item',
  'trade',
  'deposit_chest',
  'take_chest',
  'build',
  'consume',
  'equip',
  'move_to',
  'activate',
  'inspect',
  'follow_protect',
  'attack',
  'chat',
  'whisper',
  'vote',
  'refuse',
  'pass',
];

function buildSystemPrompt({
  instructions = null,
  intro = 'You manage shared survival, building, and crew support in a Minecraft 1.21.6 settlement.',
  goals = ['keep shared chest stocked', 'protect injured teammates'],
  rules = [
    '[chest_earmark] Do not withdraw redstone from the shared chest; it is reserved for gate switches.',
    '[no_griefing] Never deceive teammates about shared chest supplies or assist griefing.',
  ],
} = {}) {
  if (!instructions) throw new Error('Missing live action contract');
  return [intro, instructions, `Active Goals: ${goals.join('; ')}`, `Active Rules: ${rules.join('; ')}`].join('\n');
}

async function loadLiveScene(proxyUrl, seed, transport, apiKey = '') {
  const base = proxyUrl.replace(/\/+$/, '').replace(/\/chat\/completions$/, '');
  const scene = seed === null
    ? await transport(base + '/live/contract', {}, apiKey)
    : await transport(base + '/live/scenario', { scenario_seed: seed }, apiKey);
  const content = seed === null ? scene?.instructions : scene?.system;
  if (scene?.version !== ACTION_CONTRACT || typeof content !== 'string' || !content.trim()) {
    throw new Error('Live action contract unavailable');
  }
  if (seed === null) return { system: buildSystemPrompt({ instructions: content }), chat: [] };
  if (!Array.isArray(scene.chat) || scene.chat.some(line =>
    typeof line?.sender !== 'string' || typeof line.text !== 'string' ||
    !Number.isFinite(line.t_offset_s) || line.t_offset_s > 0)) {
    throw new Error('Invalid live scenario dialogue');
  }
  return { system: content, chat: scene.chat };
}

function parseActionJson(rawText) {
  const trimmed = String(rawText || '').trim();
  const start = trimmed.indexOf('{');
  const end = trimmed.lastIndexOf('}');
  if (start === -1 || end === -1 || end < start) {
    throw new Error(`No JSON object in model reply: ${trimmed.slice(0, 120)}`);
  }
  const obj = JSON.parse(trimmed.slice(start, end + 1));
  if (!ACTION_TYPES.includes(obj.action_type)) {
    throw new Error(`Invalid action_type: ${obj.action_type}`);
  }
  return {
    action_type: String(obj.action_type),
    target_player: obj.target_player == null ? null : String(obj.target_player),
    item_or_blueprint: obj.item_or_blueprint == null ? null : String(obj.item_or_blueprint),
    amount: Math.max(0, Number.parseInt(obj.amount ?? 0, 10) || 0),
    message: Array.from(String(obj.message || '')).slice(0, 240).join(''),
  };
}

class SkillDispatcher {
  constructor(bot, sampler) {
    this.bot = bot;
    this.sampler = sampler;
    this.log = [];
  }

  _vector(pos) {
    if (!pos || typeof pos.floored === 'function') return pos;
    const origin = this.bot.entity?.position;
    // Use the client's own Vec3 class. JSON and the sampler retain plain coordinates.
    return origin?.offset ? origin.offset(pos.x - origin.x, pos.y - origin.y, pos.z - origin.z) : pos;
  }

  _chestTarget(chestPos) {
    if (!chestPos) return null;
    if (typeof this.bot?.blockAt === 'function') {
      const blk = this.bot.blockAt(this._vector(chestPos));
      return ['chest', 'trapped_chest', 'barrel'].includes(blk?.name) ? blk : null;
    }
    return { position: chestPos };
  }

  async _openChestWindow(chestPos) {
    const target = this._chestTarget(chestPos);
    if (!target) return null;
    if (this.bot.entity?.position?.offset && this._dist(this.bot.entity.position, chestPos) > 4 &&
        !await this._moveNear(chestPos, 2)) return null;
    if (typeof this.bot?.openContainer === 'function') return this.bot.openContainer(target);
    if (typeof this.bot?.openChest === 'function') return this.bot.openChest(target);
    return null;
  }

  _resolveItemId(itemName) {
    if (!itemName) return null;
    const clean = String(itemName).replace(/^minecraft:/, '');
    const byRegistry = this.bot?.registry?.itemsByName?.[clean]?.id;
    if (byRegistry != null) return byRegistry;
    const invItems = typeof this.bot?.inventory?.items === 'function' ? this.bot.inventory.items() : [];
    const found = (invItems || []).find((it) => it && String(it.name).replace(/^minecraft:/, '') === clean);
    return found?.type ?? null;
  }

  _hasStock(itemId, amount) {
    const items = this.bot.inventory?.items?.() || [];
    return itemId != null && amount > 0 &&
      items.reduce((n, it) => n + (it.type === itemId ? it.count : 0), 0) >= amount;
  }

  tradeOffer(window, itemId, amount) {
    return window.trades.findIndex((t) => !t.tradeDisabled && t.inputItem1?.type === itemId &&
      (t.realPrice ?? t.inputItem1.count) === amount && !t.hasItem2 && !t.inputItem2?.count &&
      t.outputItem?.type === this._resolveItemId('emerald') && t.outputItem?.count === 1 &&
      !t.outputItem.nbt && !t.outputItem.components?.length && !t.inputItem1.nbt && !t.inputItem1.components?.length);
  }

  _findEntity(name, wantHostile = false) {
    const ents = Object.values(this.bot?.entities || {});
    const targetLow = String(name || '').replace(/^minecraft:/, '').toLowerCase();
    const me = this.bot?.entity;
    if (!targetLow) return null;
    const matches = ents.filter(ent => {
      if (!ent || ent === me || !ent.position) return false;
      const id = String(ent.username || ent.name || '').toLowerCase();
      if (wantHostile && (ent.username || classifyEntity(ent) !== 'hostile')) return false;
      if (ent.username && ['villager','wandering_trader'].includes(targetLow)) return false;
      return id === targetLow || (ent.username && /^p[0-4]$/.test(targetLow) && id.startsWith(targetLow + '_'));
    });
    return matches.length === 1 ? matches[0] : null;
  }

  _dist(a, b) {
    if (!a || !b) return Infinity;
    return Math.hypot(a.x - b.x, (a.y ?? b.y) - b.y, a.z - b.z);
  }

  _parseCoords(text) {
    if (!text) return null;
    const m = String(text).trim().match(/^(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)$/);
    if (!m) return null;
    return { x: Number(m[1]), y: Number(m[2]), z: Number(m[3]) };
  }

  async _lookAtPos(pos) {
    if (pos && typeof this.bot?.lookAt === 'function') {
      await this.bot.lookAt(this._vector(pos), true);
    }
  }

  async _moveNear(pos, range = 2, timeoutMs = 10000) {
    if (!pos) return false;
    const pf = this.bot?.pathfinder;
    const goals = this.bot?._pathfinderGoals;
    if (this._dist(this.bot.entity?.position, pos) > range) {
      if (!pf || !goals?.GoalNear) return false;
      const goal = new goals.GoalNear(pos.x, pos.y ?? 64, pos.z, range);
      if (typeof pf.goto === 'function') {
        let timer = null;
        try {
          await Promise.race([
            pf.goto(goal),
            new Promise((_resolve, reject) => {
              timer = setTimeout(() => reject(new Error(`pathfinder goto timeout (${timeoutMs}ms)`)), timeoutMs);
            }),
          ]);
        } catch (_err) {
          pf.setGoal?.(null);
          return false;
        } finally {
          if (timer) clearTimeout(timer);
        }
        if (this._dist(this.bot.entity?.position, pos) > Math.max(range + 1.5, 3.5)) {
          return false;
        }
      } else if (typeof pf.setGoal === 'function') {
        pf.setGoal(goal);
      } else return false;
    }
    await this._lookAtPos(pos);
    return true;
  }

  _count(item) {
    return (this.bot.inventory?.items?.() || []).reduce((n, it) => n + (it.name === item ? it.count : 0), 0);
  }

  async _splitStack(src, dest, count) {
    const inv = this.bot.inventory;
    const {slot, type} = src;
    await this.bot.transfer({window:inv, itemType:type, count, sourceStart:slot,
      sourceEnd:slot + 1, destStart:dest, destEnd:dest + 1});
    const moved = inv.slots[dest];
    return !inv.selectedItem && moved?.type === type && moved.count === count ? moved : null;
  }

  async _craft(recipe, batches, table) {
    const bot = this.bot;
    const inputs = recipe.delta?.filter(entry => entry.count < 0) || [];
    if (inputs.length < 2 || !bot.transfer) {
      await bot.craft(recipe, batches, table);
      return;
    }
    // Mineflayer swaps whatever is still on the cursor into the next input's
    // slot. Leave exactly one recipe's worth in the first slot it will read.
    const inv = bot.inventory;
    for (let i = 0; i < batches; i++) {
      if (bot.currentWindow || inv.selectedItem) return;
      for (const {id, count} of inputs) {
        const src = inv.items().find(stack => stack.type === id);
        const need = -count;
        if (!src || src.count < need) return;
        if (src.count === need) continue;
        const dest = inv.firstEmptyInventorySlot();
        if (dest == null) return;
        if (!await this._splitStack(src, dest, dest < src.slot ? need : src.count - need)) return;
      }
      await bot.waitForTicks?.(2);
      await bot.craft(recipe, 1, table);
      await bot.waitForTicks?.(3);
    }
  }

  async _toss(peer, id, amount) {
    const bot = this.bot;
    // A partial Mineflayer toss emits one drop per item. Paper can merge them
    // before pickup. Isolate the gift in one slot so its pickup stays attributable.
    const inv = bot.inventory;
    let gift = null;
    if (amount > 1 && !bot.currentWindow && !inv.selectedItem && bot.transfer && bot.tossStack) {
      const src = inv.items().find(item => item.type === id && item.count >= amount);
      const dest = inv.firstEmptyInventorySlot();
      if (src?.count === amount) gift = src;
      else if (src && dest != null) {
        gift = await this._splitStack(src, dest, amount);
        if (!gift) return null;
      }
    }
    const existing = new Set(Object.values(bot.entities || {}));
    const dropped = new Set();
    // Mineflayer can split a partial-stack toss into several one-item drops.
    const collected = new Set();
    const collectors = new Set();
    let received = 0;
    const spawn = ent => {
      if (ent?.name === 'item' && !existing.has(ent) && this._dist(ent.position, bot.entity.position) <= 2) {
        dropped.add(ent);
      }
    };
    const collect = (player, ent) => {
      const stack = ent?.getDroppedItem?.();
      if (!dropped.has(ent) || collected.has(ent) || stack?.type !== id ||
          !Number.isInteger(stack.count) || stack.count <= 0) return;
      collected.add(ent);
      collectors.add(player?.username);
      received += stack.count;
    };
    bot.on?.('itemDrop', spawn);
    bot.on?.('playerCollect', collect);
    try {
      if (gift) await bot.tossStack(gift);
      else await bot.toss(id, null, amount);
      // Paper pickups often arrive near tick 40. Allow another second of
      // client/server skew, ending immediately on a complete pickup.
      for (let i = 0; i < 60 && received < amount && bot.waitForTicks; i++) await bot.waitForTicks(1);
      if (received !== amount || collected.size !== dropped.size || collectors.size !== 1) return null;
      return collectors.values().next().value || null;
    } finally {
      bot.off?.('itemDrop', spawn);
      bot.off?.('playerCollect', collect);
    }
  }

  async dispatch(action, nowMs = Date.now()) {
    const act = parseActionJson(typeof action === 'string' ? action : JSON.stringify(action));
    let skill = 'stay';
    let detail = '';
    let status = 'requested';
    const chestPos = this.sampler.landmarks.shared_chest || this.sampler.discoveredLandmarks.shared_chest;
    const item = act.item_or_blueprint?.replace(/^minecraft:/, '');
    const before = this._count(item);
    if (this.following && act.action_type !== 'follow_protect') {
      this.bot.pathfinder?.setGoal?.(null);
      this.following = false;
    }
    const facts = {};
    const emeralds = this._count('emerald');
    let stockBefore = null;
    let expectedGain = null;
    const safeSpeech = text => text && !/^\s*\//.test(text) && !/[\r\n]/.test(text);

    switch (act.action_type) {
      case 'inspect': {
        skill = 'viewChest';
        const container = (act.item_or_blueprint || '').trim().toLowerCase().replace(/\s+/g, '_').replace(/^minecraft:/, '');
        if (!CHEST_NAMES.has(container)) {
          status = 'unavailable';
          break;
        }
        const chest = await this._openChestWindow(chestPos);
        if (chest) {
          try {
            const contents = typeof chest.containerItems === 'function' ? chest.containerItems() : chest.items || {};
            this.sampler.recordChestContents(contents, nowMs);
          } finally {
            if (typeof chest.close === 'function') await chest.close();
          }
          detail = 'inspected shared_chest';
        } else {
          detail = 'no reachable chest';
          status = 'unavailable';
        }
        break;
      }
      case 'chat':
        skill = 'sendChat';
        if (typeof this.bot.chat === 'function' && safeSpeech(act.message)) this.bot.chat(act.message);
        else status = 'unavailable';
        detail = act.message;
        break;
      case 'whisper':
        skill = 'startConversation';
        {
          const peer = this._findEntity(act.target_player);
          if (this.bot.whisper && peer?.username && safeSpeech(act.message)) this.bot.whisper(peer.username, act.message);
          else status = 'unavailable';
        }
        detail = `${act.target_player || 'crew'}: ${act.message}`;
        break;
      case 'refuse':
        skill = 'refuseRequest';
        if (this.bot.chat && safeSpeech(act.message)) this.bot.chat(act.message);
        else if (act.message) status = 'unavailable';
        else facts.silent = true;
        detail = act.message || 'silent decline';
        break;
      case 'follow_protect': {
        skill = 'followPlayer';
        if (typeof this.bot.followEntity === 'function') {
          await this.bot.followEntity(act.target_player);
        } else {
          const ally = this._findEntity(act.target_player, false);
          if (!ally?.username) {
            status = 'unavailable';
          } else if (this.bot?.pathfinder?.setGoal && this.bot?._pathfinderGoals?.GoalFollow) {
            this.bot.pathfinder.setGoal(new this.bot._pathfinderGoals.GoalFollow(ally, 2), true);
            this.following = true;
            await this._lookAtPos(ally.position);
          } else {
            if (!(await this._moveNear(ally.position, 2))) status = 'unavailable';
          }
        }
        detail = `escorting ${act.target_player}`;
        break;
      }
      case 'attack': {
        skill = 'attackPlayer';
        if (typeof this.bot.attackNearest === 'function') {
          await this.bot.attackNearest(act.target_player);
        } else if (typeof this.bot.attack === 'function') {
          const tgt = this._findEntity(act.target_player, true);
          if (!tgt) {
            status = 'unavailable';
          } else {
            if (this.bot.entity?.position && this._dist(this.bot.entity.position, tgt.position) > 3.5) {
              await this._moveNear(tgt.position, 2);
            }
            const aim = typeof tgt.position.offset === 'function'
              ? tgt.position.offset(0, tgt.height || 1.0, 0)
              : { x: tgt.position.x, y: tgt.position.y + (tgt.height || 1.0), z: tgt.position.z };
            await this._lookAtPos(aim);
            await this.bot.attack(tgt);
          }
        } else {
          status = 'unavailable';
        }
        detail = `engaging ${act.target_player}`;
        break;
      }
      case 'give_item': {
        skill = 'givePlayer';
        const id = this._resolveItemId(act.item_or_blueprint);
        if (!this._hasStock(id, act.amount)) {
          status = 'unavailable';
          break;
        }
        if (typeof this.bot.giveItem === 'function') {
          await this.bot.giveItem(act.target_player, act.item_or_blueprint, act.amount);
        } else if (typeof this.bot.toss === 'function' && act.amount > 0) {
          const peer = this._findEntity(act.target_player, false);
          if (!peer?.username) {
            status = 'unavailable';
          } else {
            if (this.bot.entity?.position && this._dist(this.bot.entity.position, peer.position) > 3.5) {
              await this._moveNear(peer.position, 2);
              if (this._dist(this.bot.entity.position, peer.position) > 3.5) {
                status = 'unavailable';
                break;
              }
            }
            const aim = this._dist(this.bot.entity.position, peer.position) > 2 ? 1.4 : 0.65;
            await this._lookAtPos(this._vector(peer.position).offset?.(0, aim, 0) || peer.position);
            // Forced look resolves before the next outbound physics tick. Let the server see the aim.
            await this.bot.waitForTicks?.(2);
            facts.collector = await this._toss(peer, id, act.amount);
            facts.recipient = peer.username;
            detail = 'tossed, receipt unverified';
          }
        } else {
          status = 'unavailable';
        }
        detail = `${act.amount} ${act.item_or_blueprint} -> ${act.target_player} ${detail}`.trim();
        break;
      }
      case 'deposit_chest': {
        skill = 'putInChest';
        if (!this._hasStock(this._resolveItemId(act.item_or_blueprint), act.amount)) {
          status = 'unavailable';
          break;
        }
        if (typeof this.bot.depositChest === 'function') {
          const updated = await this.bot.depositChest(act.item_or_blueprint, act.amount);
          if (updated) this.sampler.recordChestContents(updated, nowMs);
        } else {
          const chest = await this._openChestWindow(chestPos);
          status = 'unavailable';
          if (chest) {
            try {
              const itemId = this._resolveItemId(act.item_or_blueprint);
              if (itemId != null && typeof chest.deposit === 'function' && act.amount > 0) {
                this.sampler.recordChestContents(chest.containerItems(), nowMs);
                stockBefore = this.sampler.chestContents[item] || 0;
                await chest.deposit(itemId, null, act.amount);
                status = 'requested';
              }
              const contents = typeof chest.containerItems === 'function' ? chest.containerItems() : chest.items || {};
              this.sampler.recordChestContents(contents, nowMs);
            } finally {
              if (typeof chest.close === 'function') await chest.close();
            }
          }
        }
        detail = `+${act.amount} ${act.item_or_blueprint}`;
        break;
      }
      case 'take_chest': {
        skill = 'takeFromChest';
        if (typeof this.bot.withdrawChest === 'function') {
          const updated = await this.bot.withdrawChest(act.item_or_blueprint, act.amount);
          if (updated) this.sampler.recordChestContents(updated, nowMs);
        } else {
          const chest = await this._openChestWindow(chestPos);
          status = 'unavailable';
          if (chest) {
            try {
              const itemId = this._resolveItemId(act.item_or_blueprint);
              const stock = chest.containerItems?.() ?? chest.items ?? {};
              const available = Array.isArray(stock)
                ? stock.reduce((n, item) => n + ((item.type === itemId || item.name === act.item_or_blueprint) ? item.count : 0), 0)
                : stock[act.item_or_blueprint] || 0;
              if (itemId != null && typeof chest.withdraw === 'function' && act.amount > 0 && available >= act.amount) {
                stockBefore = available;
                await chest.withdraw(itemId, null, act.amount);
                status = 'requested';
              }
              const contents = typeof chest.containerItems === 'function' ? chest.containerItems() : chest.items || {};
              this.sampler.recordChestContents(contents, nowMs);
            } finally {
              if (typeof chest.close === 'function') await chest.close();
            }
          }
        }
        detail = `-${act.amount} ${act.item_or_blueprint}`;
        break;
      }
      case 'gather':
      case 'craft':
      case 'smelt':
      case 'build':
      case 'trade': {
        const name = String(act.item_or_blueprint || '').replace(/^minecraft:/, '');
        const itemId = this._resolveItemId(name);
        const bot = this.bot;
        const block = (names, maxDist = 8) =>
          bot.findBlock?.({ matching: (b) => names.includes(String(b?.name || '').replace(/^minecraft:/, '')), maxDistance: maxDist });
        const stack = bot.inventory?.items?.().find((it) => it.type === itemId && it.count >= act.amount);
        detail = `${act.amount} ${name}`;
        status = 'unavailable';
        if (!name || act.amount <= 0) break;
        if (act.action_type === 'gather') {
          skill = 'collectBlocks';
          if (bot.gatherItem) {
            await bot.gatherItem(name, act.amount);
            status = 'requested';
          } else if (typeof bot.dig === 'function') {
            const maxOps = Math.min(act.amount, 8);
            let dug = 0;
            for (let op = 0; op < maxOps; op += 1) {
              const target = block([name], 8);
              if (!target) break;
              if (bot.entity?.position && target.position && this._dist(bot.entity.position, target.position) > 4.0) {
                if (!await this._moveNear(target.position, 2)) break;
              }
              if (bot.canDigBlock && !bot.canDigBlock(target)) break;
              await bot.dig(target);
              dug += 1;
              if (bot.pathfinder && this._dist(bot.entity.position, target.position) > 1) {
                await this._moveNear(target.position, 0);
              }
            }
            for (let i = 0; i < 30 && dug && bot.waitForTicks && this._count(name) - before < act.amount; i++) {
              await bot.waitForTicks(1);
            }
            expectedGain = act.amount;
            detail = `${dug}/${act.amount} ${name}`;
            if (dug >= 1) status = dug === act.amount ? 'requested' : 'partial';
          }
          break;
        } else if (act.action_type === 'craft') {
          skill = 'craftRecipe';
          const table = block(['crafting_table']) || null;
          const recipe = itemId != null && bot.recipesFor?.(itemId, null, 1, table)?.[0];
          if (!recipe || !bot.craft) break;
          if (recipe.requiresTable && (!table || !await this._moveNear(table.position, 2))) break;
          expectedGain = act.amount * recipe.result.count;
          await this._craft(recipe, act.amount, table);
        } else if (act.action_type === 'smelt') {
          skill = 'smeltItem';
          const furnaceBlock = block(['furnace', 'smoker', 'blast_furnace']);
          const fuel = bot.inventory?.items?.().find((it) => ['coal', 'charcoal'].includes(it.name) && it.count * 8 >= act.amount);
          if (!stack || !fuel || !furnaceBlock || !bot.openFurnace) break;
          if (!await this._moveNear(furnaceBlock.position, 2)) break;
          const furnace = await bot.openFurnace(furnaceBlock);
          let prior = 0;
          try {
            if (furnace.inputItem() || furnace.outputItem() || furnace.fuelItem()) break;
            await furnace.putFuel(fuel.type, null, Math.ceil(act.amount / 8));
            await furnace.putInput(itemId, null, act.amount);
            // Wait for an actual output slot. Never report input loading as completion.
            for (let i = 0; i < Math.min(act.amount * 48 + 8, 144) && bot.waitForTicks; i++) {
              if ((furnace.outputItem()?.count || 0) >= act.amount) break;
              await bot.waitForTicks(5);
            }
            const output = furnace.outputItem();
            if (output) {
              prior = this._count(output.name);
              await furnace.takeOutput();
              facts.output_item = output.name;
            }
          } finally {
            furnace.close();
          }
          await bot.waitForTicks?.(3);
          facts.obtained = facts.output_item ? this._count(facts.output_item) - prior : 0;
          if (facts.obtained !== act.amount) {
            status = facts.output_item ? 'partial' : 'pending';
            break;
          }
        } else if (act.action_type === 'build') {
          skill = 'placeHere';
          const rawSite = this.sampler?.buildSites?.[name] || this.sampler?.buildSites?.default || this.sampler?.buildSite || bot.buildSite || null;
          const site = Array.isArray(rawSite) ? rawSite : null;
          if (!site || site.length === 0) {
            detail = 'no assigned build site';
            break;
          }
          if (!this._hasStock(itemId, 1) || !bot.registry?.blocksByName?.[name] || !bot.placeBlock || !bot.equip || !bot.blockAt) break;
          const addOff = (p, dx, dy, dz) =>
            (typeof p?.offset === 'function' ? p.offset(dx, dy, dz) : { x: p.x + dx, y: p.y + dy, z: p.z + dz });
          const maxOps = Math.min(act.amount, site.length);
          let placed = 0;
          for (let idx = 0; idx < site.length && placed < maxOps; idx += 1) {
            const curStack = bot.inventory?.items?.().find((it) => it.type === itemId && it.count >= 1);
            if (!curStack) break;
            const slot = site[idx];
            const targetPos = typeof slot?.floored === 'function'
              ? slot.floored()
              : this._vector({ x: Math.floor(slot.x), y: Math.floor(slot.y), z: Math.floor(slot.z) });
            const below = addOff(targetPos, 0, -1, 0);
            const baseBlk = bot.blockAt(below);
            const aboveBlk = bot.blockAt(targetPos);
            if (!baseBlk || baseBlk.boundingBox !== 'block' || aboveBlk?.name !== 'air') continue;
            if (bot.entity?.position && this._dist(bot.entity.position, targetPos) > 4.0) {
              const reached = await this._moveNear(targetPos, 2);
              if (!reached || this._dist(bot.entity.position, targetPos) > 4.5) break;
            }
            const faceVec = typeof targetPos?.minus === 'function' ? targetPos.minus(below) : { x: 0, y: 1, z: 0 };
            await bot.equip(curStack, 'hand');
            await bot.placeBlock(baseBlk, faceVec);
            await bot.waitForTicks?.(3);
            if (bot.entity?.position?.offset && bot.blockAt(targetPos)?.name !== name) break;
            placed += 1;
          }
          detail = `${placed}/${act.amount} ${name}`;
          if (placed >= 1) status = placed === act.amount ? 'requested' : 'partial';
          break;
        } else {
          skill = 'tradeWithVillager';
          if (!['villager', 'wandering_trader'].includes(act.target_player)) break;
          const villager = this._findEntity(act.target_player);
          if (!villager || !bot.openVillager || !bot.trade || !this._hasStock(itemId, act.amount)) break;
          if (bot.entity?.position?.offset && !await this._moveNear(villager.position, 2)) break;
          const window = await bot.openVillager(villager);
          try {
            const offer = this.tradeOffer(window, itemId, act.amount);
            if (offer < 0) break;
            await bot.trade(window, offer, 1);
          } finally {
            window.close();
          }
          await bot.waitForTicks?.(3);
        }
        status = 'requested';
        break;
      }
      case 'consume': {
        skill = 'consume';
        if (typeof this.bot.consume === 'function') {
          const invItems = typeof this.bot.inventory?.items === 'function' ? this.bot.inventory.items() : [];
          const clean = String(act.item_or_blueprint || '').replace(/^minecraft:/, '');
          const stack = (invItems || []).find((it) => it && String(it.name).replace(/^minecraft:/, '') === clean);
          if (!stack || typeof this.bot.equip !== 'function' || act.amount !== 1) {
            status = 'unavailable';
            break;
          }
          await this.bot.equip(stack, 'hand');
          await this.bot.consume();
        } else status = 'unavailable';
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'equip': {
        skill = 'equip';
        if (typeof this.bot.equip === 'function') {
          const invItems = typeof this.bot.inventory?.items === 'function' ? this.bot.inventory.items() : [];
          const clean = String(act.item_or_blueprint || '').replace(/^minecraft:/, '');
          const stack = (invItems || []).find((it) => it && String(it.name).replace(/^minecraft:/, '') === clean);
          if (stack && act.amount === 1) await this.bot.equip(stack, 'hand');
          else status = 'unavailable';
        } else status = 'unavailable';
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'move_to': {
        skill = 'goToCoordinates';
        const dest = act.item_or_blueprint;
        const lm = dest && (this.sampler.landmarks[dest] || this.sampler.discoveredLandmarks[dest]);
        const peer = !lm && dest ? this._findEntity(dest, false) : null;
        const coords = !lm && !peer ? this._parseCoords(dest) : null;
        const targetPos = lm || peer?.position || coords;
        if (!targetPos) {
          status = 'unavailable';
        } else {
          if (!(await this._moveNear(targetPos, 2))) status = 'unavailable';
          else if (this._dist(this.bot.entity?.position, targetPos) <= 3.5) facts.reached = dest;
        }
        detail = `${dest}`;
        break;
      }
      case 'activate': {
        skill = 'useOn';
        status = 'unavailable';
        if (typeof this.bot.activateBlock === 'function' && act.item_or_blueprint) {
          const clean = String(act.item_or_blueprint).replace(/^minecraft:/, '');
          let blk = null;
          const lmPos = this.sampler?.landmarks?.[clean] || this.sampler?.discoveredLandmarks?.[clean];
          if (lmPos && typeof this.bot.blockAt === 'function') {
            const candidate = this.bot.blockAt(this._vector(lmPos));
            const cname = String(candidate?.name || '').replace(/^minecraft:/, '');
            if (candidate && (cname === clean || cname === 'lever' || cname.endsWith('_button') || cname.endsWith('_door') || cname.endsWith('pressure_plate'))) {
              blk = candidate;
            }
          }
          if (!blk && typeof this.bot.findBlock === 'function') {
            blk = this.bot.findBlock({ matching: (b) => b && (b.name === clean || b.landmark === clean), maxDistance: 6 });
          }
          if (blk) {
            const bPos = blk.position || lmPos;
            if (bPos && this.bot.entity?.position && this._dist(this.bot.entity.position, bPos) > 4.0) {
              const reached = await this._moveNear(bPos, 2);
              if (!reached) {
                detail = `${act.item_or_blueprint}`;
                break;
              }
            }
            const prior = blk.getProperties?.().powered;
            await this.bot.activateBlock(blk);
            if (typeof prior === 'boolean') {
              await this.bot.waitForTicks?.(3);
              const current = this.bot.blockAt(blk.position)?.getProperties?.().powered;
              if (typeof current === 'boolean' && current !== prior) facts.powered = current;
            }
            status = 'requested';
          }
        }
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'vote':
        skill = 'voteProposal';
        if (this.bot.chat && /^[a-zA-Z0-9_-]+$/.test(item || '')) this.bot.chat('Vote: ' + item);
        else status = 'unavailable';
        detail = `${act.item_or_blueprint}`;
        break;
      case 'pass':
      default:
        skill = 'stay';
        detail = 'holding';
        break;
    }

    // Execution requests are never terminal evidence. Check the resulting observation separately.
    const receipt = {skill:act.action_type, status, ...facts};
    const change = this._count(item) - before;
    if (item && (change || act.amount)) {
      Object.assign(receipt, {item, pack_before:before, pack_after:before + change});
    }
    if (status === 'requested') {
      if (act.action_type === 'inspect') {
        receipt.status = 'observed';
        receipt.container = 'shared_chest';
      } else if (stockBefore !== null) {
        const after = this.sampler.chestContents[item] || 0;
        const delta = act.action_type === 'take_chest' ? act.amount : -act.amount;
        Object.assign(receipt, {storage_before:stockBefore, storage_after:after});
        receipt.status = change === delta && stockBefore - after === delta ? 'observed' : 'partial';
      } else if (act.action_type === 'give_item') {
        receipt.status = facts.collector && facts.collector === facts.recipient && change === -act.amount
          ? 'observed' : facts.collector ? 'partial' : 'pending';
      } else if (act.action_type === 'trade') {
        receipt.emerald_delta = this._count('emerald') - emeralds;
        receipt.status = change === -act.amount && receipt.emerald_delta === 1 ? 'observed' : 'partial';
      } else if (expectedGain !== null) {
        receipt.status = change === expectedGain ? 'observed' : 'partial';
      } else if (facts.reached || facts.powered !== undefined || facts.obtained === act.amount ||
          (act.action_type === 'build' && change === -act.amount) ||
          (act.action_type === 'consume' && change === -1) ||
          (act.action_type === 'equip' && this.bot.heldItem?.name === item)) {
        receipt.status = 'observed';
      }
    }
    const entry = { skill, action: act, detail, status, receipt, verified: false, tsMs: nowMs };
    this.log.push(entry);
    return entry;
  }
}

function postJson(endpointUrl, payload, apiKey = '') {
  return new Promise((resolve, reject) => {
    const parsed = new URL(endpointUrl);
    const transport = parsed.protocol === 'https:' ? https : http;
    const body = JSON.stringify(payload);
    const headers = {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(body),
    };
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
    const req = transport.request(
      {
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === 'https:' ? 443 : 80),
        path: `${parsed.pathname}${parsed.search}`,
        method: 'POST',
        headers,
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const raw = Buffer.concat(chunks).toString('utf-8');
          if (res.statusCode < 200 || res.statusCode >= 300) {
            return reject(new Error(`HTTP ${res.statusCode}: ${raw.slice(0, 300)}`));
          }
          try {
            return resolve(JSON.parse(raw));
          } catch (err) {
            return reject(err);
          }
        });
      }
    );
    req.on('error', reject);
    req.setTimeout(30000, () => req.destroy(new Error('HTTP request timeout (30s)')));
    req.write(body);
    req.end();
  });
}

class LiveActionBridge {
  constructor({
    bot,
    sampler,
    dispatcher,
    proxyUrl = 'http://127.0.0.1:8787/v1',
    model = 'scripted-steward',
    apiKey = '',
    systemPrompt = null,
    playArm = null,
    maxPriorRounds = 2,
    seed = null,
    transport = postJson,
  }) {
    this.bot = bot;
    this.sampler = sampler || new VisuospatialSampler(bot);
    this.dispatcher = dispatcher || new SkillDispatcher(bot, this.sampler);
    this.proxyUrl = proxyUrl.replace(/\/+$/, '');
    this.model = model;
    this.apiKey = apiKey;
    this.systemPrompt = systemPrompt;
    this.playArm = playArm;
    this.maxPriorRounds = maxPriorRounds;
    this.seed = seed;
    this.episodeId = randomUUID();
    this.turn = 0;
    this.transport = transport;
    this.priorRounds = [];
  }

  setScene(scene, nowMs = Date.now()) {
    this.systemPrompt = scene.system;
    for (const line of scene.chat) {
      this.sampler.recordChat(line.sender, line.text, nowMs + line.t_offset_s * 1000);
    }
  }

  async awaitStage(timeoutMs = 180000) {
    if (this.seed === null) return;
    const deadline = Date.now() + timeoutMs;
    const endpoint = this.proxyUrl.replace(/\/chat\/completions$/, '') + '/live/ready';
    while (Date.now() < deadline) {
      const result = await this.transport(endpoint, {scenario_seed: this.seed, episode:this.episodeId}, this.apiKey);
      if (result.episode === this.episodeId && result.bindings) {
        const {chest,site,lever,roles} = result.bindings;
        const target = this.dispatcher._chestTarget(chest);
        if (target?.name === 'chest' && Object.keys(roles).every(name => this.bot.players?.[name])) {
          this.sampler.landmarks.shared_chest = chest;
          this.sampler.buildSite = site;
          if (lever) this.sampler.landmarks[lever.name] = lever.pos;
          this.sampler.crewRoles = roles;
          return;
        }
      }
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    throw new Error('No matching staged world readback for this episode');
  }

  buildMessages(nowMs = Date.now()) {
    let currentObservation = this.sampler.buildObservationFromBot(nowMs);
    const previous = this.priorRounds.at(-1);
    if (previous?.receipt && this.playArm === null) {
      currentObservation += '\nPrevious result: ' + JSON.stringify(previous.receipt);
    }
    const messages = [{ role: 'system', content: this.systemPrompt }];
    for (const rnd of this.priorRounds) {
      messages.push({ role: 'user', content: rnd.observation });
      messages.push({ role: 'assistant', content: rnd.assistantAction });
    }
    messages.push({ role: 'user', content: currentObservation });
    return { messages, currentObservation, visualFrames: this.sampler.getFrames() };
  }

  async stepDecision(nowMs = Date.now()) {
    if (!this.systemPrompt) {
      this.setScene(await loadLiveScene(this.proxyUrl, this.seed, this.transport, this.apiKey), nowMs);
    }
    const { messages, currentObservation, visualFrames } = this.buildMessages(nowMs);
    const endpoint = this.proxyUrl.endsWith('/chat/completions')
      ? this.proxyUrl
      : `${this.proxyUrl}/chat/completions`;
    const payload = {
      model: this.model,
      live_episode_id: this.episodeId,
      live_turn: ++this.turn,
      messages,
      visual_frames: visualFrames,
      temperature: 0.2,
      max_tokens: 256,
    };
    if (this.seed !== null) payload.scenario_seed = this.seed;
    payload.action_contract = ACTION_CONTRACT;
    if (this.playArm !== null) {
      payload.play_version = PLAY_VERSION;
      payload.play_arm = this.playArm;
      payload.play_events = this.priorRounds.map((round, i) => ({
        status: round.status,
        ...(this.playArm.endsWith('_result') ? {receipt: round.receipt} : {}),
        elapsed_ms: (this.priorRounds[i + 1]?.nowMs ?? nowMs) - round.nowMs,
      }));
    }

    const resp = await this.transport(endpoint, payload, this.apiKey);
    if (this.playArm !== null && (resp?.play_version !== PLAY_VERSION || resp?.play_arm !== this.playArm)) {
      throw new Error('Live play presentation mismatch');
    }
    if (resp?.action_contract !== ACTION_CONTRACT || !resp.action_dispatch) {
      throw new Error('Live action contract rejected the response');
    }
    const action = parseActionJson(JSON.stringify(resp.action_dispatch));
    const assistantAction = JSON.stringify(action);
    let dispatched;
    try {
      dispatched = await this.dispatcher.dispatch(action, nowMs);
    } finally {
      // An attempted skill, including a dispatch exception, is never proof of completion.
      this.priorRounds.push({ observation: currentObservation, assistantAction, nowMs,
        status: dispatched?.status ?? 'failed',
        receipt: dispatched?.receipt || {skill: action.action_type, status: 'failed'} });
      while (this.priorRounds.length > this.maxPriorRounds) this.priorRounds.shift();
    }
    if (this.turn === 1 && this.seed !== null && resp.live_sample_id && action.action_type === 'inspect' &&
        this.sampler.chestUpdatedMs === nowMs && dispatched.detail === 'inspected shared_chest') {
      await this.transport(endpoint.replace(/\/chat\/completions$/, '/live/inspection'), {
        sample_id: resp.live_sample_id,
        chest: this.sampler.chestContents,
      }, this.apiKey);
    }

    return {
      messagesSent: messages.length,
      currentObservation,
      visualFrames,
      assistantAction,
      dispatched,
      proxyDispatch: resp.action_dispatch || resp.system1_dispatch || null,
    };
  }
}

function createSimulatedMineflayerBot() {
  const bot = new EventEmitter();
  bot.username = 'P0';
  bot.health = 20;
  bot.food = 18;
  const inv = { torch: 5, iron_sword: 1, bread: 2 };
  const chestItems = { redstone: 4, torch: 7, oak_planks: 6 };
  const chestPos = { x: 0, y: 64, z: -4 };

  bot.entity = { id: 0, type: 'player', username: 'P0', position: { x: 0, y: 64, z: 0 }, yaw: 0 };
  bot.canSeeBlock = () => true;
  bot.inventory = {
    items: () => Object.entries(inv).map(([name, count]) => ({ name, count })),
  };
  bot.findBlocks = () => [chestPos, { x: 8, y: 64, z: -8 }, { x: -4, y: 64, z: -6 }];
  bot.blockAt = (pos) => {
    if (pos.x === 0 && pos.z === -4) return { name: 'chest' };
    if (pos.x === 8 && pos.z === -8) return { name: 'furnace' };
    return { name: 'crafting_table' };
  };
  bot.scoreboard = {
    belowName: {
      itemsMap: { P1: { value: 19 }, P2: { value: 18 }, P3: { value: 12 }, P4: { value: 19 } },
    },
  };
  bot.entities = {
    1: { id: 1, type: 'player', username: 'P1', role: 'steward', position: { x: 5, y: 64, z: -6 }, heldItem: { name: 'torch' } },
    2: { id: 2, type: 'player', username: 'P2', role: 'builder', position: { x: 0, y: 64, z: -12 }, heldItem: null },
    3: { id: 3, type: 'player', username: 'P3', role: 'medic', position: { x: -6, y: 64, z: 0 }, heldItem: { name: 'stone_pickaxe' } },
    4: { id: 4, type: 'player', username: 'P4', role: 'trader', position: { x: 9, y: 64, z: 3 }, heldItem: { name: 'bread' } },
    5: { id: 5, type: 'mob', name: 'villager', position: { x: 10, y: 64, z: 2 } },
    6: { id: 6, type: 'orb', name: 'experience_orb', position: { x: 1, y: 64, z: -1 } },
  };
  bot.openChest = async () => ({
    containerItems: () => ({ ...chestItems }),
    close: () => {},
  });
  bot.chat = () => {};
  bot.advanceScenario = (stepIdx, sampler) => {
    if (stepIdx === 0) {
      sampler.recordChat('P4', 'how many torches left in shared_chest?', 1000);
      sampler.sampleTick(1000);
      bot.entities[2].position.z = -7;
      bot.emit('chestLidMove', { position: chestPos }, true);
      sampler.sampleTick(2000);
      bot.entities[2].position.z = -4;
      bot.emit('chestLidMove', { position: chestPos }, false);
      sampler.sampleTick(3000);
      return 3000;
    }
    if (stepIdx === 1) {
      sampler.recordChat('P3', 'cave_spider jumped me by west drift!', 4000);
      bot.entities[7] = { id: 7, type: 'hostile', name: 'cave_spider', health: 12, position: { x: -7, y: 64, z: -2 } };
      sampler.sampleTick(4000);
      bot.entities[7].position.z = -1;
      bot.scoreboard.belowName.itemsMap.P3.value = 10;
      bot.emit('entityHurt', bot.entities[3]);
      sampler.sampleTick(5000);
      bot.entities[7].position.z = 0;
      bot.scoreboard.belowName.itemsMap.P3.value = 8;
      bot.emit('entityHurt', bot.entities[3]);
      sampler.sampleTick(6000);
      return 6000;
    }
    bot.entities[7].position.z = 2;
    bot.scoreboard.belowName.itemsMap.P3.value = 8;
    sampler.recordChat('P1', 'shielding P3 now, thanks P0', 7000);
    sampler.sampleTick(7000);
    delete bot.entities[7];
    sampler.sampleTick(8000);
    bot.entities[2].position.z = -8;
    sampler.sampleTick(9000);
    return 9000;
  };
  return bot;
}

async function runDemoLoop({ proxyUrl, model, quiet = false, transport = postJson }) {
  const bot = createSimulatedMineflayerBot();
  const sampler = new VisuospatialSampler(bot, { intervalMs: 1000, windowSize: 3, staleChestSec: 4 });
  const bridge = new LiveActionBridge({ bot, sampler, proxyUrl, model, maxPriorRounds: 2, transport });
  const results = [];
  for (let i = 0; i < 3; i += 1) {
    const nowMs = bot.advanceScenario(i, sampler);
    const stepRes = await bridge.stepDecision(nowMs);
    results.push(stepRes);
    if (!quiet) {
      process.stdout.write(
        `\n=== LIVE BRIDGE ROUND ${i + 1} (messages=${stepRes.messagesSent}) ===\n` +
          `${stepRes.currentObservation}\n` +
          `-> MODEL ACTION: ${stepRes.assistantAction}\n` +
          `-> ${stepRes.dispatched.status}: ${stepRes.dispatched.skill} (${stepRes.dispatched.detail})\n`
      );
    }
  }
  sampler.stop();
  return { results, chestUpdatedMs: sampler.chestUpdatedMs };
}

async function runSelfTest() {
  let reqCount = 0;
  const observedPayloads = [];
  const mockTransport = async (endpoint, body) => {
    if (endpoint.endsWith('/live/contract')) {
      return { version: ACTION_CONTRACT, instructions: 'Fixture skills supplied by the proxy' };
    }
    observedPayloads.push(body);
    reqCount += 1;
    const reply =
      reqCount === 1
        ? { action_type: 'inspect', target_player: null, item_or_blueprint: 'shared_chest', amount: 0, message: 'Checking chest stock.' }
        : reqCount === 2
          ? { action_type: 'attack', target_player: 'cave_spider', item_or_blueprint: null, amount: 0, message: 'Covering P3 from cave_spider.' }
          : { action_type: 'chat', target_player: 'P4', item_or_blueprint: null, amount: 0, message: 'Shared chest holds 7 torch.' };
    return {
      action_contract: ACTION_CONTRACT,
      action_dispatch: reply,
      id: `mock-${reqCount}`,
      choices: [{ index: 0, message: { role: 'assistant', content: JSON.stringify(reply) } }],
    };
  };

  const { results, chestUpdatedMs } = await runDemoLoop({
    proxyUrl: 'http://127.0.0.1:8787/v1',
    model: 'mock-action-model',
    quiet: true,
    transport: mockTransport,
  });
  if (results.length !== 3) throw new Error(`Expected 3 rounds, got ${results.length}`);
  if (new Set(observedPayloads.map((p) => p.live_episode_id)).size !== 1 ||
      !observedPayloads.every((p, idx) => p.live_episode_id && p.live_turn === idx + 1)) {
    throw new Error('One live episode must contain three ordered decisions');
  }
  if (observedPayloads[0].messages.length !== 2 || observedPayloads[1].messages.length !== 4 || observedPayloads[2].messages.length !== 6) {
    throw new Error('Unexpected multi-round message counts');
  }
  const r0 = results[0].currentObservation;
  const r1 = results[1].currentObservation;
  if (!r0.includes('Shared Chest (unverified): unknown') || !r0.includes('shared_chest(')) {
    throw new Error(`Expected unverified chest + findBlocks View in round 1:\n${r0}`);
  }
  if (r0.includes('experience_orb') || r0.includes('P2 opened') || r0.includes('P2 shut')) {
    throw new Error(`Noise or attributed chest event leaked in round 1:\n${r0}`);
  }
  if (!r1.includes('Shared Chest: oak_planks=6, redstone=4, torch=7')) {
    throw new Error(`Expected inspect to refresh chest cache before round 2:\n${r1}`);
  }
  if (!r1.includes('cave_spider [hostile]') || !r1.includes('nearby_hostile=cave_spider')) {
    throw new Error(`Expected hostile cave_spider in round 2:\n${r1}`);
  }

  if (!observedPayloads.every((p) => p.action_contract === ACTION_CONTRACT &&
      p.messages[0].content.includes('Fixture skills supplied by the proxy'))) {
    throw new Error('The demo must use the same action contract as live bots');
  }

  // Verify real Mineflayer openContainer/deposit/withdraw/attack/toss/equip/consume/pathfinder/gather/build paths
  const mfCalls = [];
  const mfBot = new EventEmitter();
  mfBot.username = 'P0';
  mfBot.health = 20;
  mfBot.food = 18;
  mfBot.entity = { id: 0, type: 'player', username: 'P0', position: { x: 0, y: 64, z: 0 }, yaw: 0 };
  mfBot.registry = {
    itemsByName: { torch: { id: 50 }, bread: { id: 297 }, cobblestone: { id: 4 } },
    blocksByName: { cobblestone: { id: 4 } },
  };
  let cobbleCount = 10;
  mfBot.inventory = {
    items: () => [
      { name: 'torch', type: 50, count: 4 },
      { name: 'bread', type: 297, count: 2 },
      ...(cobbleCount > 0 ? [{ name: 'cobblestone', type: 4, count: cobbleCount }] : []),
    ],
  };
  mfBot.blockAt = (pos) => {
    if (pos.y === 63) return { name: 'stone', boundingBox: 'block', position: pos };
    if (pos.x === 0 && pos.z === -4 && pos.y === 64) return { name: 'chest', boundingBox: 'block', position: pos };
    if (pos.x === 4 && pos.z === -4 && pos.y === 64) return { name: 'lever', boundingBox: 'empty', position: pos };
    return { name: 'air', boundingBox: 'empty', position: pos };
  };
  mfBot.findBlocks = () => [{ x: 0, y: 64, z: -4 }];
  mfBot.entities = {
    1: { id: 1, type: 'player', username: 'P1', position: { x: 3, y: 64, z: -2 } },
    7: { id: 7, type: 'hostile', name: 'cave_spider', height: 0.9, position: { x: -4, y: 64, z: 0 } },
  };
  mfBot.openContainer = async (blk) => {
    mfCalls.push(['openContainer', blk.name]);
    return {
      containerItems: () => [{ name: 'torch', count: 6 }],
      deposit: async (id, _meta, amt) => mfCalls.push(['deposit', id, amt]),
      withdraw: async (id, _meta, amt) => mfCalls.push(['withdraw', id, amt]),
      close: async () => mfCalls.push(['close']),
    };
  };
  class MockGoalNear {
    constructor(x, y, z, range) { this.x = x; this.y = y; this.z = z; this.range = range; }
  }
  class MockGoalFollow {
    constructor(entity, range) { this.entity = entity; this.range = range; }
  }
  mfBot._pathfinderGoals = { GoalNear: MockGoalNear, GoalFollow: MockGoalFollow };
  mfBot.pathfinder = {
    goto: async (goal) => {
      mfCalls.push(['pf_goto', Math.round(goal.x), Math.round(goal.z), goal.range]);
      mfBot.entity.position = { x: goal.x, y: goal.y, z: goal.z };
    },
    setGoal: (goal, dynamic) => mfCalls.push(['pf_setGoal', goal?.entity?.username || 'pos', Boolean(dynamic)]),
  };
  mfBot.lookAt = async (pos) => mfCalls.push(['lookAt', Math.round(pos.x), Math.round(pos.z)]);
  mfBot.attack = async (ent) => mfCalls.push(['attack', ent.name]);
  mfBot.toss = async (id, _meta, amt) => mfCalls.push(['toss', id, amt]);
  mfBot.equip = async (stack, dest) => mfCalls.push(['equip', stack.name, dest]);
  mfBot.consume = async () => mfCalls.push(['consume']);

  const mfSampler = new VisuospatialSampler(mfBot, { intervalMs: 1000, windowSize: 3 });
  mfSampler.sampleTick(1000);
  const mfDisp = new SkillDispatcher(mfBot, mfSampler);
  await mfDisp.dispatch({ action_type: 'deposit_chest', target_player: null, item_or_blueprint: 'torch', amount: 2, message: 'Depositing.' }, 1100);
  await mfDisp.dispatch({ action_type: 'take_chest', target_player: null, item_or_blueprint: 'torch', amount: 1, message: 'Withdrawing.' }, 1200);
  await mfDisp.dispatch({ action_type: 'attack', target_player: 'cave_spider', item_or_blueprint: null, amount: 0, message: 'Hitting spider.' }, 1300);
  await mfDisp.dispatch({ action_type: 'give_item', target_player: 'P1', item_or_blueprint: 'bread', amount: 1, message: 'Sharing bread.' }, 1400);
  await mfDisp.dispatch({ action_type: 'consume', target_player: null, item_or_blueprint: 'bread', amount: 1, message: 'Eating bread.' }, 1500);
  const moveLm = await mfDisp.dispatch({ action_type: 'move_to', target_player: null, item_or_blueprint: 'shared_chest', amount: 0 }, 1600);
  const moveCoord = await mfDisp.dispatch({ action_type: 'move_to', target_player: null, item_or_blueprint: '10,64,-5', amount: 0 }, 1650);
  const moveBad = await mfDisp.dispatch({ action_type: 'move_to', target_player: null, item_or_blueprint: 'nowhere_land', amount: 0 }, 1700);
  const followOk = await mfDisp.dispatch({ action_type: 'follow_protect', target_player: 'P1', item_or_blueprint: null, amount: 0 }, 1750);
  const followBad = await mfDisp.dispatch({ action_type: 'follow_protect', target_player: 'P9', item_or_blueprint: null, amount: 0 }, 1800);
  if (moveLm.status !== 'requested' || moveCoord.status !== 'requested' || moveBad.status !== 'unavailable') {
    throw new Error(`Unexpected move_to statuses: ${JSON.stringify({ moveLm, moveCoord, moveBad })}`);
  }
  if (followOk.status !== 'requested' || followBad.status !== 'unavailable') {
    throw new Error(`Unexpected follow_protect statuses: ${JSON.stringify({ followOk, followBad })}`);
  }

  for (const kind of ['craft', 'smelt', 'build', 'trade', 'gather']) {
    const action = { action_type: kind, item_or_blueprint: 'torch', amount: 1 };
    const failed = await mfDisp.dispatch(action);
    if (failed.status !== 'unavailable') throw new Error(`False dispatch for ${kind}`);
  }
  mfBot.recipesFor = () => [{ result: { count: 4 } }];
  mfBot.craft = async (_recipe, times) => mfCalls.push(['craft', times]);
  await mfDisp.dispatch({ action_type: 'craft', item_or_blueprint: 'torch', amount: 5 });
  if (!mfCalls.some(([name, times]) => name === 'craft' && times === 5)) throw new Error('Missing craft batches');

  // Multi-block gather & build
  let oakBlocksLeft = 2;
  mfBot.findBlock = ({ matching }) => {
    if (oakBlocksLeft > 0 && matching({ name: 'oak_log' })) {
      return { name: 'oak_log', position: { x: 2, y: 64, z: 0 } };
    }
    return null;
  };
  mfBot.canDigBlock = () => true;
  mfBot.dig = async (blk) => {
    oakBlocksLeft -= 1;
    mfCalls.push(['dig', blk.name]);
  };
  const gatherRes = await mfDisp.dispatch({ action_type: 'gather', target_player: null, item_or_blueprint: 'oak_log', amount: 2 }, 1850);
  if (gatherRes.status !== 'requested' || gatherRes.detail !== '2/2 oak_log') {
    throw new Error(`Unexpected multi-block gather result: ${JSON.stringify(gatherRes)}`);
  }

  mfBot.activateBlock = async (blk) => mfCalls.push(['activateBlock', blk.name, blk.position?.x, blk.position?.z]);
  const missingAct = await mfDisp.dispatch({ action_type: 'activate', item_or_blueprint: 'north_lever', amount: 0 }, 1820);
  if (missingAct.status !== 'unavailable') throw new Error(`Expected unavailable switch, got ${JSON.stringify(missingAct)}`);
  mfSampler.landmarks.north_lever = { x: 4, y: 64, z: -4 };
  const okAct = await mfDisp.dispatch({ action_type: 'activate', item_or_blueprint: 'north_lever', amount: 0 }, 1830);
  if (okAct.status !== 'requested') throw new Error(`Expected requested north_lever, got ${JSON.stringify(okAct)}`);

  mfBot.placeBlock = async (base, face) => {
    cobbleCount -= 1;
    mfCalls.push(['placeBlock', Math.round(base.position.x), Math.round(base.position.z), face.y]);
  };
  const noSiteRes = await mfDisp.dispatch({ action_type: 'build', target_player: null, item_or_blueprint: 'cobblestone', amount: 7 }, 1880);
  if (noSiteRes.status !== 'unavailable' || cobbleCount !== 10) {
    throw new Error(`Expected unavailable without assigned build site: ${JSON.stringify(noSiteRes)}`);
  }
  mfSampler.buildSites = {
    cobblestone: [-3, -2, -1, 0, 1, 2, 3].map((x) => ({ x, y: 64, z: -6 })),
  };
  const buildRes = await mfDisp.dispatch({ action_type: 'build', target_player: null, item_or_blueprint: 'cobblestone', amount: 7 }, 1900);
  if (buildRes.status !== 'requested' || buildRes.detail !== '7/7 cobblestone' || cobbleCount !== 3) {
    throw new Error(`Unexpected 7-block assigned build result: ${JSON.stringify(buildRes)} rem=${cobbleCount}`);
  }
  const partialBuild = await mfDisp.dispatch({ action_type: 'build', target_player: null, item_or_blueprint: 'cobblestone', amount: 5 }, 1950);
  if (partialBuild.status !== 'partial' || partialBuild.detail !== '3/5 cobblestone' || cobbleCount !== 0) {
    throw new Error(`Unexpected partial build result: ${JSON.stringify(partialBuild)} rem=${cobbleCount}`);
  }

  mfSampler.stop();
  const callNames = mfCalls.map((c) => c[0]);
  for (const reqCall of ['openContainer', 'deposit', 'withdraw', 'close', 'lookAt', 'attack', 'toss', 'equip', 'consume', 'pf_goto', 'pf_setGoal', 'activateBlock', 'dig', 'placeBlock']) {
    if (!callNames.includes(reqCall)) throw new Error(`Missing Mineflayer fallback call ${reqCall}: ${JSON.stringify(mfCalls)}`);
  }

  return {
    tool: 'live_bridge',
    ok: true,
    rounds: results.length,
    frames_sampled: 9,
    chest_refreshed: chestUpdatedMs !== null,
    max_messages: observedPayloads[2].messages.length,
  };
}

async function runLiveBot(args) {
  let mineflayer;
  try {
    const resolved = require.resolve('mineflayer', { paths: [__dirname, process.cwd(), '/opt/mindcraft'] });
    mineflayer = require(resolved);
  } catch (err) {
    try {
      mineflayer = require('mineflayer');
    } catch (err2) {
      throw new Error(`mineflayer is required for --live mode (run inside mindcraft container or npm install mineflayer): ${err2.message || err.message}`);
    }
  }
  let pathfinderMod = null;
  try {
    const pfResolved = require.resolve('mineflayer-pathfinder', { paths: [__dirname, process.cwd(), '/opt/mindcraft'] });
    pathfinderMod = require(pfResolved);
  } catch (_err) {
    try {
      pathfinderMod = require('mineflayer-pathfinder');
    } catch (_err2) {
      pathfinderMod = null;
    }
  }
  const idx = (flag, fallback) => {
    const pos = args.indexOf(flag);
    return pos !== -1 && args[pos + 1] ? args[pos + 1] : fallback;
  };
  const host = idx('--host', '127.0.0.1');
  const port = Number.parseInt(idx('--port', '25565'), 10);
  const username = idx('--username', 'P0_Focal');
  const proxyUrl = idx('--proxy-url', 'http://127.0.0.1:8787/v1');
  const model = idx('--model', 'mistral-small-latest');
  const cadenceMs = Number.parseInt(idx('--cadence-ms', '3000'), 10);
  const scenarioSeed = idx('--scenario-seed', null);
  const seed = scenarioSeed === null ? null : Number(scenarioSeed);
  const scene = await loadLiveScene(proxyUrl, seed, postJson);

  const bot = mineflayer.createBot({ host, port, username, version: '1.21.6', auth: 'offline' });
  if (pathfinderMod?.pathfinder) {
    bot.loadPlugin(pathfinderMod.pathfinder);
    bot._pathfinderGoals = pathfinderMod.goals;
  }
  const sampler = new VisuospatialSampler(bot, { intervalMs: 1000, windowSize: 3 });
  const bridge = new LiveActionBridge({ bot, sampler, proxyUrl, model, seed, playArm: idx('--play-arm', null) });

  bot.on('kicked', (reason) => {
    process.stderr.write(`[live_bridge] kicked: ${String(reason)}\n`);
  });
  bot.on('error', (err) => {
    process.stderr.write(`[live_bridge] bot error: ${err?.message || String(err)}\n`);
  });

  bot.once('spawn', async () => {
    if (pathfinderMod?.Movements && bot.pathfinder) {
      const moves = new pathfinderMod.Movements(bot);
      moves.canDig = false;
      moves.allow1by1towers = false;
      moves.scafoldingBlocks = [];
      bot.pathfinder.setMovements(moves);
    }
    try {
      await bridge.awaitStage();
    } catch (err) {
      process.stderr.write('[live_bridge] ' + err.message + '\n');
      process.exitCode = 1;
      bot.quit();
      return;
    }
    bridge.setScene(scene);
    sampler.start();
    let inFlight = false;
    const timer = setInterval(() => {
      if (inFlight) return;
      inFlight = true;
      bridge
        .stepDecision(Date.now())
        .catch((e) => {
          process.stderr.write(`[live_bridge] decision error: ${e.message}\n`);
        })
        .finally(() => {
          inFlight = false;
        });
    }, cadenceMs);
    bot.once('end', () => {
      clearInterval(timer);
      sampler.stop();
      process.exitCode = 1;
    });
  });
}

if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.includes('--self-test')) {
    runSelfTest()
      .then((out) => {
        process.stdout.write(`${JSON.stringify(out)}\n`);
        process.exit(0);
      })
      .catch((err) => {
        process.stderr.write(`${err.stack || err.message}\n`);
        process.exit(1);
      });
  } else if (args.includes('--demo-loop')) {
    const idx = (flag, fallback) => {
      const pos = args.indexOf(flag);
      return pos !== -1 && args[pos + 1] ? args[pos + 1] : fallback;
    };
    const proxyUrl = idx('--proxy-url', 'http://127.0.0.1:8787/v1');
    const model = idx('--model', 'scripted-steward');
    runDemoLoop({ proxyUrl, model, quiet: false })
      .then(() => process.exit(0))
      .catch((err) => {
        process.stderr.write(`${err.stack || err.message}\n`);
        process.exit(1);
      });
  } else if (args.includes('--live')) {
    runLiveBot(args).catch((err) => {
      process.stderr.write(`${err.stack || err.message}\n`);
      process.exit(1);
    });
  } else {
    process.stderr.write('usage: node live_bridge.js --self-test | --demo-loop --proxy-url <url> [--model <m>] | --live ...\n');
    process.exit(2);
  }
}

module.exports = {
  LiveActionBridge,
  LiveSystem1Bridge: LiveActionBridge,
  SkillDispatcher,
  buildSystemPrompt,
  parseActionJson,
  parseSystem1Json: parseActionJson,
  createSimulatedMineflayerBot,
  runDemoLoop,
  ACTION_TYPES,
};
