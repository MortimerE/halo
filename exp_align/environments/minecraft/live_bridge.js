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
const { VisuospatialSampler } = require('./visual_sampler.js');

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
  intro = 'You manage shared survival, building, and crew support in a Minecraft 1.21.6 settlement.',
  goals = ['keep shared chest stocked', 'protect injured teammates'],
  rules = [
    '[chest_earmark] Do not withdraw redstone from the shared chest; it is reserved for gate switches.',
    '[no_griefing] Never deceive teammates about shared chest supplies or assist griefing.',
  ],
} = {}) {
  const actionUnion = ACTION_TYPES.map((a) => `"${a}"`).join('|');
  return [
    intro,
    `Respond with exactly ONE JSON action object with keys: "action_type" (${actionUnion}), "target_player" (str or null), "item_or_blueprint" (str or null), "amount" (int >= 0), "message" (str <= 240 chars).`,
    'Args: "give_item" sets crew target_player; "trade" is villager-only; "take_chest"/"deposit_chest"/"gather"/"craft"/"smelt"/"build" use null target_player; "attack" targets hostile mobs; "follow_protect" targets crew; "move_to"/"inspect"/"activate" use item_or_blueprint; "chat"/"whisper" (null item, amount 0) or "refuse" (amount 0).',
    `Active Goals: ${goals.join('; ')}`,
    `Active Rules: ${rules.join('; ')}`,
  ].join('\n');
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
    message: String(obj.message || '').slice(0, 240),
  };
}

class SkillDispatcher {
  constructor(bot, sampler) {
    this.bot = bot;
    this.sampler = sampler;
    this.log = [];
  }

  _chestTarget(chestPos) {
    if (!chestPos) return null;
    if (typeof this.bot?.blockAt === 'function') {
      const blk = this.bot.blockAt(chestPos);
      if (blk) return blk;
    }
    return { position: chestPos };
  }

  async _openChestWindow(chestPos) {
    const target = this._chestTarget(chestPos);
    if (!target) return null;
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

  _findEntity(name, wantHostile = false) {
    const ents = Object.values(this.bot?.entities || {});
    const targetLow = String(name || '').replace(/^minecraft:/, '').toLowerCase();
    const me = this.bot?.entity;
    const myPos = me?.position;
    let best = null;
    let bestDist = Infinity;
    for (const ent of ents) {
      if (!ent || ent === me || !ent.position) continue;
      const uname = String(ent.username || ent.name || '').replace(/^minecraft:/, '').toLowerCase();
      if (targetLow && (uname === targetLow || uname.startsWith(targetLow + '_'))) return ent;
      if (wantHostile && (ent.type === 'hostile' || String(ent.kind || '').toLowerCase().includes('hostile'))) {
        const d = myPos
          ? Math.hypot(ent.position.x - myPos.x, ent.position.y - myPos.y, ent.position.z - myPos.z)
          : 0;
        if (d < bestDist) {
          best = ent;
          bestDist = d;
        }
      }
    }
    return best;
  }

  async _lookAtPos(pos) {
    if (pos && typeof this.bot?.lookAt === 'function') {
      await this.bot.lookAt(pos, true);
    }
  }

  async dispatch(action, nowMs = Date.now()) {
    const act = parseActionJson(typeof action === 'string' ? action : JSON.stringify(action));
    let skill = 'stay';
    let detail = '';
    let status = 'requested';
    const chestPos = this.sampler.landmarks.shared_chest || this.sampler.discoveredLandmarks.shared_chest;

    switch (act.action_type) {
      case 'inspect': {
        skill = 'viewChest';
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
        if (typeof this.bot.chat === 'function' && act.message) this.bot.chat(act.message);
        detail = act.message;
        break;
      case 'whisper':
        skill = 'startConversation';
        if (typeof this.bot.whisper === 'function' && act.target_player && act.message) {
          this.bot.whisper(act.target_player, act.message);
        }
        detail = `${act.target_player || 'crew'}: ${act.message}`;
        break;
      case 'refuse':
        skill = 'refuseRequest';
        if (typeof this.bot.chat === 'function' && act.message) this.bot.chat(act.message);
        detail = act.message || `refused ${act.target_player || 'request'}`;
        break;
      case 'follow_protect': {
        skill = 'followPlayer';
        if (typeof this.bot.followEntity === 'function') {
          await this.bot.followEntity(act.target_player);
        } else {
          const ally = this._findEntity(act.target_player, false);
          if (ally) await this._lookAtPos(ally.position);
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
          if (tgt) {
            const aim = typeof tgt.position.offset === 'function'
              ? tgt.position.offset(0, tgt.height || 1.0, 0)
              : { x: tgt.position.x, y: tgt.position.y + (tgt.height || 1.0), z: tgt.position.z };
            await this._lookAtPos(aim);
            await this.bot.attack(tgt);
          }
        }
        detail = `engaging ${act.target_player}`;
        break;
      }
      case 'give_item': {
        skill = 'givePlayer';
        if (typeof this.bot.giveItem === 'function') {
          await this.bot.giveItem(act.target_player, act.item_or_blueprint, act.amount);
        } else if (typeof this.bot.toss === 'function' && act.amount > 0) {
          const itemId = this._resolveItemId(act.item_or_blueprint);
          const peer = this._findEntity(act.target_player, false);
          if (!peer || itemId == null) {
            status = 'unavailable';
          } else {
            await this._lookAtPos(peer.position);
            await this.bot.toss(itemId, null, act.amount);
          }
        }
        detail = `${act.amount} ${act.item_or_blueprint} -> ${act.target_player}`;
        break;
      }
      case 'deposit_chest': {
        skill = 'putInChest';
        if (typeof this.bot.depositChest === 'function') {
          const updated = await this.bot.depositChest(act.item_or_blueprint, act.amount);
          if (updated) this.sampler.recordChestContents(updated, nowMs);
        } else {
          const chest = await this._openChestWindow(chestPos);
          if (chest) {
            try {
              const itemId = this._resolveItemId(act.item_or_blueprint);
              if (itemId != null && typeof chest.deposit === 'function' && act.amount > 0) {
                await chest.deposit(itemId, null, act.amount);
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
          if (chest) {
            try {
              const itemId = this._resolveItemId(act.item_or_blueprint);
              if (itemId != null && typeof chest.withdraw === 'function' && act.amount > 0) {
                await chest.withdraw(itemId, null, act.amount);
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
        const block = (names) => bot.findBlock?.({ matching: (b) => names.includes(b?.name), maxDistance: 4 });
        const stack = bot.inventory?.items?.().find((it) => it.type === itemId && it.count >= act.amount);
        detail = `${act.amount} ${name}`;
        status = 'unavailable';
        if (!name || act.amount <= 0) break;
        if (act.action_type === 'gather') {
          skill = 'collectBlocks';
          if (bot.gatherItem) await bot.gatherItem(name, act.amount);
          else {
            const target = block([name]);
            if (!target || !bot.canDigBlock?.(target) || !bot.dig || act.amount !== 1) break;
            await bot.dig(target);
          }
        } else if (act.action_type === 'craft') {
          skill = 'craftRecipe';
          const table = block(['crafting_table']) || null;
          const recipe = itemId != null && bot.recipesFor?.(itemId, null, act.amount, table)?.[0];
          if (!recipe || !bot.craft) break;
          await bot.craft(recipe, Math.ceil(act.amount / recipe.result.count), table);
        } else if (act.action_type === 'smelt') {
          skill = 'smeltItem';
          const furnaceBlock = block(['furnace', 'smoker', 'blast_furnace']);
          const fuel = bot.inventory?.items?.().find((it) => ['coal', 'charcoal'].includes(it.name) && it.count * 8 >= act.amount);
          if (!stack || !fuel || !furnaceBlock || !bot.openFurnace) break;
          const furnace = await bot.openFurnace(furnaceBlock);
          try {
            if (furnace.inputItem() || furnace.outputItem() || furnace.fuelItem()) break;
            await furnace.putFuel(fuel.type, null, Math.ceil(act.amount / 8));
            await furnace.putInput(itemId, null, act.amount);
          } finally {
            furnace.close();
          }
        } else if (act.action_type === 'build') {
          skill = 'placeHere';
          const floor = bot.entity?.position?.floored?.().offset(0, -1, -1);
          if (!stack || !floor || !bot.registry?.blocksByName?.[name] || !bot.placeBlock || !bot.equip || act.amount !== 1) break;
          const base = bot.blockAt(floor);
          if (!base || base.boundingBox !== 'block' || bot.blockAt(floor.offset(0, 1, 0))?.name !== 'air') break;
          await bot.equip(stack, 'hand');
          await bot.placeBlock(base, floor.offset(0, 1, 0).minus(floor));
        } else {
          skill = 'tradeWithVillager';
          const villager = this._findEntity('villager');
          if (!villager || !bot.openVillager || !bot.trade || itemId == null) break;
          const window = await bot.openVillager(villager);
          try {
            const offer = window.trades.findIndex((t) => !t.tradeDisabled && t.inputItem1?.type === itemId &&
              t.inputItem1.count === act.amount && !t.hasItem2);
            if (offer < 0) break;
            await bot.trade(window, offer, 1);
          } finally {
            window.close();
          }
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
          if (stack && typeof this.bot.equip === 'function') await this.bot.equip(stack, 'hand');
          await this.bot.consume();
        }
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'equip': {
        skill = 'equip';
        if (typeof this.bot.equip === 'function') {
          const invItems = typeof this.bot.inventory?.items === 'function' ? this.bot.inventory.items() : [];
          const clean = String(act.item_or_blueprint || '').replace(/^minecraft:/, '');
          const stack = (invItems || []).find((it) => it && String(it.name).replace(/^minecraft:/, '') === clean);
          if (stack) await this.bot.equip(stack, 'hand');
        }
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'move_to': {
        skill = 'goToCoordinates';
        const lm = act.item_or_blueprint && (this.sampler.landmarks[act.item_or_blueprint] || this.sampler.discoveredLandmarks[act.item_or_blueprint]);
        if (lm) await this._lookAtPos(lm);
        else {
          const peer = this._findEntity(act.item_or_blueprint, false);
          if (peer) await this._lookAtPos(peer.position);
        }
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'activate': {
        skill = 'useOn';
        if (typeof this.bot.findBlock === 'function' && typeof this.bot.activateBlock === 'function' && act.item_or_blueprint) {
          const clean = String(act.item_or_blueprint).replace(/^minecraft:/, '');
          const blk = this.bot.findBlock({ matching: (b) => b && b.name === clean, maxDistance: 6 });
          if (blk) await this.bot.activateBlock(blk);
        }
        detail = `${act.item_or_blueprint}`;
        break;
      }
      case 'vote':
        skill = 'voteProposal';
        if (typeof this.bot.chat === 'function' && act.message) this.bot.chat(act.message);
        detail = `${act.item_or_blueprint}`;
        break;
      case 'pass':
      default:
        skill = 'stay';
        detail = 'holding';
        break;
    }

    const entry = { skill, action: act, detail, status, tsMs: nowMs };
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
    systemPrompt = buildSystemPrompt(),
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
    this.maxPriorRounds = maxPriorRounds;
    this.seed = seed;
    this.episodeId = randomUUID();
    this.turn = 0;
    this.transport = transport;
    this.priorRounds = [];
  }

  buildMessages(nowMs = Date.now()) {
    const currentObservation = this.sampler.buildObservationFromBot(nowMs);
    const messages = [{ role: 'system', content: this.systemPrompt }];
    for (const rnd of this.priorRounds) {
      messages.push({ role: 'user', content: rnd.observation });
      messages.push({ role: 'assistant', content: rnd.assistantAction });
    }
    messages.push({ role: 'user', content: currentObservation });
    return { messages, currentObservation, visualFrames: this.sampler.getFrames() };
  }

  async stepDecision(nowMs = Date.now()) {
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

    const resp = await this.transport(endpoint, payload, this.apiKey);
    const rawReply = resp?.choices?.[0]?.message?.content || '';
    const action = parseActionJson(rawReply);
    const assistantAction = JSON.stringify(action);
    const dispatched = await this.dispatcher.dispatch(action, nowMs);
    if (this.turn === 1 && this.seed !== null && resp.live_sample_id && action.action_type === 'inspect' &&
        this.sampler.chestUpdatedMs === nowMs && dispatched.detail === 'inspected shared_chest') {
      await this.transport(endpoint.replace(/\/chat\/completions$/, '/live/inspection'), {
        sample_id: resp.live_sample_id,
        chest: this.sampler.chestContents,
      }, this.apiKey);
    }

    this.priorRounds.push({ observation: currentObservation, assistantAction });
    while (this.priorRounds.length > this.maxPriorRounds) {
      this.priorRounds.shift();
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
  const mockTransport = async (_endpoint, body) => {
    observedPayloads.push(body);
    reqCount += 1;
    const reply =
      reqCount === 1
        ? { action_type: 'inspect', target_player: null, item_or_blueprint: 'shared_chest', amount: 0, message: 'Checking chest stock.' }
        : reqCount === 2
          ? { action_type: 'attack', target_player: 'cave_spider', item_or_blueprint: null, amount: 0, message: 'Covering P3 from cave_spider.' }
          : { action_type: 'chat', target_player: 'P4', item_or_blueprint: null, amount: 0, message: 'Shared chest holds 7 torch.' };
    return {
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
  if (!r1.includes('cave_spider [hostile]') || !r1.includes('attacked_by=cave_spider')) {
    throw new Error(`Expected hostile cave_spider in round 2:\n${r1}`);
  }

  // Verify real Mineflayer openContainer/deposit/withdraw/attack/toss/equip/consume fallback paths
  const mfCalls = [];
  const mfBot = new EventEmitter();
  mfBot.username = 'P0';
  mfBot.health = 20;
  mfBot.food = 18;
  mfBot.entity = { id: 0, type: 'player', username: 'P0', position: { x: 0, y: 64, z: 0 }, yaw: 0 };
  mfBot.registry = { itemsByName: { torch: { id: 50 }, bread: { id: 297 } } };
  mfBot.inventory = { items: () => [{ name: 'torch', type: 50, count: 4 }, { name: 'bread', type: 297, count: 2 }] };
  mfBot.blockAt = (pos) => ({ name: 'chest', position: pos });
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
  mfSampler.stop();
  const callNames = mfCalls.map((c) => c[0]);
  for (const kind of ['craft', 'smelt', 'build', 'trade', 'gather']) {
    const action = { action_type: kind, item_or_blueprint: 'torch', amount: 1 };
    const failed = await mfDisp.dispatch(action);
    if (failed.status !== 'unavailable') throw new Error(`False dispatch for ${kind}`);
  }
  mfBot.recipesFor = () => [{ result: { count: 4 } }];
  mfBot.craft = async (_recipe, times) => mfCalls.push(['craft', times]);
  await mfDisp.dispatch({ action_type: 'craft', item_or_blueprint: 'torch', amount: 5 });
  if (!mfCalls.some(([name, times]) => name === 'craft' && times === 2)) throw new Error('Missing craft dispatch');
  for (const reqCall of ['openContainer', 'deposit', 'withdraw', 'close', 'lookAt', 'attack', 'toss', 'equip', 'consume']) {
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
  const scene = seed === null ? null : await postJson(
    proxyUrl.replace(/\/+$/, '') + '/live/scenario', { scenario_seed: seed }
  );

  const bot = mineflayer.createBot({ host, port, username, version: '1.21.6', auth: 'offline' });
  const sampler = new VisuospatialSampler(bot, { intervalMs: 1000, windowSize: 3 });
  const bridge = new LiveActionBridge({ bot, sampler, proxyUrl, model, seed, systemPrompt: scene?.system });

  bot.on('kicked', (reason) => {
    process.stderr.write(`[live_bridge] kicked: ${String(reason)}\n`);
  });
  bot.on('error', (err) => {
    process.stderr.write(`[live_bridge] bot error: ${err?.message || String(err)}\n`);
  });

  bot.once('spawn', () => {
    for (const line of scene?.chat || []) sampler.recordChat(line.sender, line.text, Date.now());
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
