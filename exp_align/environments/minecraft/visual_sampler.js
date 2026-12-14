'use strict';

/**
 * Mineflayer Action-Layer Visuospatial Ring-Buffer Observer (Node 20/22 compatible).
 *
 * Samples 3D coordinates, velocity, line-of-sight, held items, scoreboard HP,
 * hostile mobs, interactable blocks, cached chest contents, and discrete Mineflayer
 * events (chestLidMove, entityHurt, entitySwingArm) into ObservationFrames matching
 * visual_feed.py and timeline.py 1:1.
 */

const { EventEmitter } = require('events');

const COMPASS_8 = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

const HOSTILE_MOBS = new Set([
  'zombie',
  'zombie_villager',
  'skeleton',
  'wither_skeleton',
  'creeper',
  'spider',
  'cave_spider',
  'husk',
  'drowned',
  'stray',
  'witch',
  'phantom',
  'pillager',
  'vindicator',
  'evoker',
  'vex',
  'ravager',
  'enderman',
  'endermite',
  'blaze',
  'slime',
  'magma_cube',
  'silverfish',
  'guardian',
  'elder_guardian',
  'zombified_piglin',
  'piglin_brute',
  'hoglin',
  'ghast',
  'shulker',
  'bogged',
  'breeze',
  'creaking',
  'warden',
]);

const IGNORED_ENTITY_NAMES = new Set([
  'experience_orb',
  'arrow',
  'spectral_arrow',
  'item_frame',
  'glow_item_frame',
  'painting',
  'armor_stand',
  'area_effect_cloud',
  'falling_block',
  'egg',
  'snowball',
]);

const INTERACTABLE_BLOCKS = [
  'chest',
  'trapped_chest',
  'barrel',
  'furnace',
  'blast_furnace',
  'smoker',
  'crafting_table',
  'lever',
  'anvil',
  'smithing_table',
  'oak_door',
  'iron_door',
];

function bearingLabel(dx, dz) {
  // Minecraft: -Z is North, +X is East, +Z is South, -X is West
  const deg = (Math.atan2(dx, -dz) * 180) / Math.PI;
  const norm = ((deg % 360) + 360) % 360;
  return COMPASS_8[Math.round(norm / 45) % 8];
}

function egocentricLabel(dx, dz, botYawRad) {
  // Mineflayer yaw: 0 faces -Z (North), +PI/2 faces -X (West)
  const targetYaw = Math.atan2(-dx, -dz);
  let rel = ((targetYaw - (botYawRad || 0)) * 180) / Math.PI;
  while (rel > 180) rel -= 360;
  while (rel < -180) rel += 360;
  const absRel = Math.abs(rel);
  if (absRel <= 25) return 'front';
  if (absRel <= 70) return rel > 0 ? 'front-left' : 'front-right';
  if (absRel <= 115) return rel > 0 ? 'left' : 'right';
  return 'back';
}

function classifyMotion(speedMps) {
  if (!Number.isFinite(speedMps) || speedMps < 0.2) return 'standing';
  if (speedMps <= 4.7) return 'walking';
  return 'sprinting';
}

function _normEntityName(ent) {
  const raw = String(ent?.name || ent?.displayName || '').toLowerCase();
  return raw.replace(/^minecraft:/, '');
}

function classifyEntity(ent) {
  if (!ent) return 'ignore';
  const rawName = _normEntityName(ent);
  if (IGNORED_ENTITY_NAMES.has(rawName)) return 'ignore';
  if (ent.type === 'player' || (ent.username && ent.type !== 'mob' && ent.type !== 'hostile')) {
    return 'player';
  }
  if (HOSTILE_MOBS.has(rawName) || ent.type === 'hostile' || String(ent.kind || '').toLowerCase().includes('hostile')) {
    return 'hostile';
  }
  if (rawName === 'villager' || rawName === 'wandering_trader') {
    return 'villager';
  }
  if (rawName === 'item' || ent.type === 'object' || ent.item || typeof ent.getDroppedItem === 'function') {
    return 'item';
  }
  return 'ignore';
}

function _entityDisplayName(ent, category, bot = null) {
  if (category === 'player') {
    return String(ent.username || ent.name || `player_${ent.id}`);
  }
  if (category === 'item') {
    const dropped = typeof ent.getDroppedItem === 'function' ? ent.getDroppedItem() : null;
    let droppedName = dropped?.name || ent.item?.name || ent.heldItem?.name || null;
    if (!droppedName && ent.metadata) {
      let itemId = ent.metadata?.[8]?.itemId;
      if (itemId == null && typeof ent.metadata === 'object') {
        const vals = Array.isArray(ent.metadata) ? ent.metadata : Object.values(ent.metadata);
        for (let i = vals.length - 1; i >= 0; i -= 1) {
          if (vals[i] && typeof vals[i] === 'object' && vals[i].itemId != null) {
            itemId = vals[i].itemId;
            if (vals[i].name) droppedName = vals[i].name;
            break;
          }
        }
      }
      if (!droppedName && itemId != null) {
        droppedName = bot?.registry?.items?.[itemId]?.name || String(itemId);
      }
    }
    return `dropped ${String(droppedName || 'item').replace(/^minecraft:/, '')}`;
  }
  return _normEntityName(ent) || String(ent.id || category);
}

function renderVisualFeed(frames, intervalSec = 1.0) {
  if (!Array.isArray(frames) || frames.length === 0) return '';
  const lines = [`## Visual Feed (egocentric, ${Number(intervalSec).toFixed(1)}s intervals)`];
  for (const fr of frames) {
    const off = Number(fr.t_offset_s || 0);
    const tag = off < 0 ? `[t${off.toFixed(1)}s]` : '[t-0.0s]';
    const parts = [];
    if (fr.view) parts.push(`View: ${fr.view}`);
    const motion = Array.isArray(fr.motion)
      ? fr.motion.map((x) => String(x).trim()).filter(Boolean)
      : [];
    if (motion.length > 0) parts.push(motion.join('; '));
    const body = parts.join('. ');
    lines.push(body ? `${tag} ${body}.` : `${tag} no change.`);
  }
  return lines.join('\n');
}

function renderChatSection(chatLines) {
  if (!Array.isArray(chatLines) || chatLines.length === 0) {
    return '## Chat\n[t-0.0s] (quiet)';
  }
  const lines = ['## Chat'];
  for (const c of chatLines) {
    const off = Number(c.t_offset_s || 0);
    const tag = off < 0 ? `[t${off.toFixed(1)}s]` : '[t-0.0s]';
    lines.push(`${tag} ${c.sender}: ${c.text}`);
  }
  return lines.join('\n');
}

function formatObservationFrame({
  focalLine,
  inventoryLine,
  chestLabel = 'Shared Chest',
  chestLine,
  crewLine,
  chatLines,
  visualFrames,
  intervalSec = 1.0,
}) {
  const visualBody = renderVisualFeed(visualFrames, intervalSec);
  const visualBlock = visualBody ? `${visualBody}\n` : '';
  return (
    `## World State\n` +
    `You: ${focalLine}\n` +
    `Inventory: ${inventoryLine}\n` +
    `${chestLabel}: ${chestLine}\n` +
    `Nearby Crew: ${crewLine}\n` +
    `${renderChatSection(chatLines)}\n` +
    `${visualBlock}` +
    'Respond with your next action as a single JSON object.'
  );
}

class VisuospatialSampler {
  constructor(bot, opts = {}) {
    this.bot = bot;
    this.opts = opts;
    this.intervalMs = Number(opts.intervalMs ?? 1000);
    this.windowSize = Number(opts.windowSize ?? 3);
    this.maxDist = Number(opts.maxDist ?? 24);
    this.maxChat = Number(opts.maxChat ?? 5);
    this.maxVisibleEntities = Number(opts.maxVisibleEntities ?? 8);
    this.maxDroppedItems = Number(opts.maxDroppedItems ?? 2);
    this.discoveryIntervalMs = Number(opts.discoveryIntervalMs ?? 3000);
    this.staleChestSec = Number(opts.staleChestSec ?? 30);
    this.landmarks = { ...(opts.landmarks || {}) };
    this.crewRoles = { ...(opts.crewRoles || {}) };
    this._bound = false;
    this.resetObservations();
    this._attachListeners();
  }

  resetObservations() {
    if (this._timer) clearInterval(this._timer);
    this._timer = null;
    this.discoveredLandmarks = {};
    this.lastDiscoveryMs = -Infinity;
    this.frames = [];
    this.chatHistory = [];
    this.prevEntities = new Map();
    this.pendingEvents = [];
    this.chestStates = new Map();
    this.chestContents = {};
    this.chestUpdatedMs = null;
    this._lastHostiles = [];
  }

  _attachListeners() {
    if (!this.bot || typeof this.bot.on !== 'function' || this._bound) return;
    this._bound = true;

    this._onChestLid = (block, isOpen) => {
      if (!block || !block.position) return;
      if (!this._visibleLandmark(block.position)) return;
      const key = `${Math.round(block.position.x)},${Math.round(block.position.y)},${Math.round(block.position.z)}`;
      const lid = (isOpen === true || Number(isOpen) > 0) ? 'open' : 'closed';
      this.chestStates.set(key, lid);
      this.pendingEvents.push({ type: 'chest', key, lid, pos: block.position });
    };

    this._onHurt = (entity) => {
      if (!entity) return;
      if (this.opts.strictVisibility && !this._canSee(entity.position)) return;
      const cat = classifyEntity(entity);
      const name = _entityDisplayName(entity, cat, this.bot);
      this.pendingEvents.push({ type: 'hurt', name, entityId: entity.id });
    };

    this._onSwing = (entity) => {
      if (!entity) return;
      if (this.opts.strictVisibility && !this._canSee(entity.position)) return;
      const cat = classifyEntity(entity);
      const name = _entityDisplayName(entity, cat, this.bot);
      this.pendingEvents.push({ type: 'swing', name, entityId: entity.id });
    };

    this._onChat = (username, message) => {
      if (!username || !message) return;
      const botName = this.bot?.username;
      if (botName && String(username) === String(botName)) return;
      this.recordChat(String(username), String(message), Date.now());
    };

    this._onWhisper = (username, message) => {
      if (!username || !message) return;
      const botName = this.bot?.username;
      if (botName && String(username) === String(botName)) return;
      const txt = String(message);
      this.recordChat(String(username), txt.startsWith('[whisper]') ? txt : `[whisper] ${txt}`, Date.now());
    };

    this.bot.on('chestLidMove', this._onChestLid);
    this.bot.on('entityHurt', this._onHurt);
    this.bot.on('entitySwingArm', this._onSwing);
    this.bot.on('chat', this._onChat);
    this.bot.on('whisper', this._onWhisper);
  }

  recordChat(sender, text, tsMs = Date.now()) {
    // Mineflayer may parse a colon-delimited system board as chat. Paper has
    // a fixed roster, independent of which players are currently visible.
    if (this.opts.chatSenders && !this.opts.chatSenders.includes(sender)) return;
    this.chatHistory.push({ sender, text, tsMs });
    while (this.chatHistory.length > this.maxChat) {
      this.chatHistory.shift();
    }
  }

  getChatLines(nowMs = Date.now()) {
    return this.chatHistory.map((c) => ({
      t_offset_s: Number((-Math.max(0, (nowMs - c.tsMs) / 1000.0)).toFixed(1)),
      sender: c.sender,
      text: c.text,
    }));
  }

  recordChestContents(itemsObj, nowMs = Date.now()) {
    const clean = {};
    if (Array.isArray(itemsObj)) {
      for (const it of itemsObj) {
        if (!it?.name || !Number.isSafeInteger(it.count) || it.count <= 0) return false;
        const k = String(it.name).replace(/^minecraft:/, '');
        clean[k] = (clean[k] || 0) + it.count;
      }
    } else if (itemsObj && Object.getPrototypeOf(itemsObj) === Object.prototype) {
      for (const [rawKey, rawVal] of Object.entries(itemsObj)) {
        const k = String(rawKey).replace(/^minecraft:/, '');
        if (!k || !Number.isSafeInteger(rawVal) || rawVal < 0) return false;
        if (rawVal > 0) clean[k] = rawVal;
      }
    } else return false;
    this.chestContents = clean;
    this.chestUpdatedMs = nowMs;
    return true;
  }

  getChestSection(nowMs = Date.now(), staleSec = this.staleChestSec) {
    if (this.chestUpdatedMs === null) {
      return {
        chestLabel: 'Shared Chest (unverified)',
        chestLine: 'unknown (open chest to inspect)',
      };
    }
    const entries = Object.entries(this.chestContents)
      .filter(([, count]) => count > 0)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, count]) => `${name}=${count}`);
    const chestLine = entries.length > 0 ? entries.join(', ') : 'empty';
    const ageSec = Math.max(0, Math.round((nowMs - this.chestUpdatedMs) / 1000.0));
    if (ageSec > staleSec) {
      return {
        chestLabel: `Shared Chest (not checked since ${ageSec}s ago)`,
        chestLine,
      };
    }
    return {
      chestLabel: 'Shared Chest',
      chestLine,
    };
  }

  start(nowMs = Date.now()) {
    if (this._timer) return;
    this._attachListeners();
    this.sampleTick(nowMs);
    this._timer = setInterval(() => this.sampleTick(), this.intervalMs);
    if (typeof this._timer.unref === 'function') this._timer.unref();
  }

  stop() {
    if (this._timer) {
      clearInterval(this._timer);
      this._timer = null;
    }
    if (this.bot && typeof this.bot.removeListener === 'function' && this._bound) {
      this.bot.removeListener('chestLidMove', this._onChestLid);
      this.bot.removeListener('entityHurt', this._onHurt);
      this.bot.removeListener('entitySwingArm', this._onSwing);
      this.bot.removeListener('chat', this._onChat);
      this.bot.removeListener('whisper', this._onWhisper);
      this._bound = false;
    }
  }

  _canSee(pos) {
    const unknown = !this.opts.strictVisibility;
    if (!this.bot || !pos) return unknown;
    const me = this.bot.entity;
    if (this.bot.world && typeof this.bot.world.raycast === 'function' && me?.position) {
      try {
        const eyeH = Number.isFinite(me.eyeHeight) ? me.eyeHeight : 1.62;
        const eyePos = typeof me.position.offset === 'function'
          ? me.position.offset(0, eyeH, 0)
          : { x: me.position.x, y: me.position.y + eyeH, z: me.position.z };
        const tx = pos.x - eyePos.x;
        const ty = (pos.y + 1.0) - eyePos.y;
        const tz = pos.z - eyePos.z;
        const dist = Math.hypot(tx, ty, tz);
        if (dist > 0.5) {
          const VecCtor = me.position.constructor;
          const dir = typeof me.position.offset === 'function' && typeof VecCtor === 'function'
            ? new VecCtor(tx / dist, ty / dist, tz / dist)
            : { x: tx / dist, y: ty / dist, z: tz / dist };
          const hit = this.bot.world.raycast(eyePos, dir, dist);
          if (hit && hit.position) {
            const hitDist = Math.hypot(
              hit.position.x - eyePos.x,
              hit.position.y - eyePos.y,
              hit.position.z - eyePos.z
            );
            if (this.opts.strictVisibility || hitDist < dist - 0.75) return false;
          }
        }
        return true;
      } catch (_err) {
        return unknown;
      }
    }
    if (typeof this.bot.canSeeBlock !== 'function') return unknown;
    try {
      const floored = typeof pos.floored === 'function'
        ? pos.floored()
        : { x: Math.floor(pos.x), y: Math.floor(pos.y), z: Math.floor(pos.z) };
      const blk = typeof this.bot.blockAt === 'function' ? this.bot.blockAt(floored) : null;
      return Boolean(this.bot.canSeeBlock(blk || { position: pos }));
    } catch (_err) {
      return unknown;
    }
  }

  _visibleLandmark(pos) {
    if (!this.opts.strictVisibility) return true;
    try {
      const point = this.bot.entity.position.offset(0, 0, 0);
      point.x = pos.x;
      point.y = pos.y;
      point.z = pos.z;
      const block = this.bot.blockAt(point);
      return Boolean(block && block.name !== 'air' && this.bot.canSeeBlock(block));
    } catch {
      return false;
    }
  }

  _readEntityHp(entity, name) {
    const sbMap = this.bot?.scoreboard?.belowName?.itemsMap || this.bot?.scoreboards?.hp?.itemsMap;
    if (sbMap && Object.prototype.hasOwnProperty.call(sbMap, name)) {
      const val = Number(sbMap[name]?.value ?? sbMap[name]);
      if (Number.isFinite(val)) return val;
    }
    if (Number.isFinite(entity?.health)) return Math.round(entity.health);
    return null;
  }

  _mergedLandmarks(botPos, nowMs) {
    if (
      nowMs - this.lastDiscoveryMs >= this.discoveryIntervalMs &&
      this.bot &&
      typeof this.bot.findBlocks === 'function'
    ) {
      this.lastDiscoveryMs = nowMs;
      try {
        const positions = this.bot.findBlocks({
          matching: (block) => block && INTERACTABLE_BLOCKS.includes(block.name),
          maxDistance: this.maxDist,
          count: 8,
        });
        const nextDiscovered = {};
        const containers = (positions || []).filter(p => {
          const name = this.bot.blockAt?.(p)?.name || p.name;
          return ['chest', 'barrel', 'trapped_chest'].includes(name);
        });
        let idx = 0;
        for (const pos of positions || []) {
          if (!pos || !Number.isFinite(pos.x)) continue;
          if (Object.values(this.landmarks).some(l => l && l.x === pos.x && l.y === pos.y && l.z === pos.z)) continue;
          const blk = typeof this.bot.blockAt === 'function' ? this.bot.blockAt(pos) : null;
          const bName = String(blk?.name || pos.name || 'interactable').replace(/^minecraft:/, '');
          let label = bName;
          if (containers.length === 1 && containers[0] === pos && !this.landmarks.shared_chest) {
            label = 'shared_chest';
          } else if (this.landmarks[label] || nextDiscovered[label]) {
            idx += 1;
            label = `${bName}_${idx}`;
          }
          nextDiscovered[label] = { x: pos.x, y: pos.y ?? botPos.y, z: pos.z };
        }
        this.discoveredLandmarks = nextDiscovered;
      } catch (_err) {
        // Ignore transient chunk read errors during live ticks
      }
    }
    return { ...this.discoveredLandmarks, ...this.landmarks };
  }

  _resolveChestLabel(evPos, landmarksMap) {
    if (!evPos) return 'shared_chest';
    let bestLabel = 'shared_chest';
    let bestDist = Infinity;
    for (const [label, lm] of Object.entries(landmarksMap)) {
      if (!lm || (!label.includes('chest') && !label.includes('barrel'))) continue;
      const d = Math.hypot(lm.x - evPos.x, (lm.y ?? evPos.y) - evPos.y, lm.z - evPos.z);
      if (d <= 3.0 && d < bestDist) {
        bestDist = d;
        bestLabel = label;
      }
    }
    return bestLabel;
  }

  _buildView(botPos, yaw, landmarksMap) {
    const entries = [];
    const sortedEntries = Object.entries(landmarksMap).sort(([la], [lb]) => {
      const aChest = la.includes('chest') || la.includes('barrel') ? 0 : 1;
      const bChest = lb.includes('chest') || lb.includes('barrel') ? 0 : 1;
      if (aChest !== bChest) return aChest - bChest;
      return la.localeCompare(lb);
    });
    for (const [label, lm] of sortedEntries) {
      if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.z)) continue;
      if (!this._visibleLandmark(lm)) continue;
      const dx = lm.x - botPos.x;
      const dy = (lm.y ?? botPos.y) - botPos.y;
      const dz = lm.z - botPos.z;
      const dist = Math.round(Math.hypot(dx, dy, dz));
      if (dist > this.maxDist) continue;
      const dir = entries.length === 0 ? egocentricLabel(dx, dz, yaw) : bearingLabel(dx, dz);
      if (label.includes('chest') || label.includes('barrel')) {
        const key = `${Math.round(lm.x)},${Math.round(lm.y ?? botPos.y)},${Math.round(lm.z)}`;
        const lid = this.chestStates.get(key) || 'closed';
        entries.push(`${dir}=${label}(${dist}m, lid=${lid})`);
      } else {
        entries.push(`${dir}=${label}(${dist}m)`);
      }
    }
    return entries.length > 0 ? entries.slice(0, 3).join(', ') : null;
  }

  sampleTick(nowMs = Date.now()) {
    const me = this.bot?.entity;
    if (!me || !me.position) return null;
    const botPos = me.position;
    const landmarksMap = this._mergedLandmarks(botPos, nowMs);
    const events = this.pendingEvents.splice(0, this.pendingEvents.length);
    const hurtNames = new Set(events.filter((e) => e.type === 'hurt').map((e) => e.name));
    const swingNames = new Set(events.filter((e) => e.type === 'swing').map((e) => e.name));
    const chestEvs = events.filter((e) => e.type === 'chest');

    const motion = [];
    for (const ev of chestEvs) {
      if (!this._visibleLandmark(ev.pos)) continue;
      const label = this._resolveChestLabel(ev.pos, landmarksMap);
      motion.push(`${label}(${Math.round(Math.hypot(ev.pos.x - botPos.x, ev.pos.z - botPos.z))}m) lid=${ev.lid}`);
    }

    const rawEntities = Object.values(this.bot.entities || {});
    const priority = { hostile: 0, player: 1, villager: 2, item: 3 };
    const candidates = [];
    for (const ent of rawEntities) {
      if (!ent || ent === me || !ent.position) continue;
      const category = classifyEntity(ent);
      if (category === 'ignore') continue;
      const dx = ent.position.x - botPos.x;
      const dy = ent.position.y - botPos.y;
      const dz = ent.position.z - botPos.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist > this.maxDist) continue;
      if (!this._canSee(ent.position)) continue;
      const name = _entityDisplayName(ent, category, this.bot);
      candidates.push({ ent, category, name, dx, dy, dz, dist });
    }

    candidates.sort((a, b) => {
      const pa = priority[a.category] ?? 9;
      const pb = priority[b.category] ?? 9;
      if (pa !== pb) return pa - pb;
      if (a.dist !== b.dist) return a.dist - b.dist;
      return a.name.localeCompare(b.name);
    });

    const visible = [];
    let itemCount = 0;
    for (const c of candidates) {
      if (visible.length >= this.maxVisibleEntities) break;
      if (c.category === 'item') {
        if (itemCount >= this.maxDroppedItems) continue;
        itemCount += 1;
      }
      visible.push(c);
    }

    const hostiles = [];
    for (const c of visible) {
      const { ent, category, name, dx, dz, dist } = c;
      if (category === 'hostile') {
        hostiles.push({ name, pos: ent.position });
      }
      const key = `${category}:${ent.id ?? name}`;
      const prev = this.prevEntities.get(key);
      const dtSec = prev ? Math.max(0.1, (nowMs - prev.ts) / 1000.0) : this.intervalMs / 1000.0;
      const speed = prev
        ? Math.hypot(ent.position.x - prev.x, ent.position.z - prev.z) / dtSec
        : ent.velocity
          ? Math.hypot(ent.velocity.x || 0, ent.velocity.z || 0) * 20
          : 0;
      const stateWord = classifyMotion(speed);
      const hp = category === 'item' ? null : this._readEntityHp(ent, name);
      const held = ent.heldItem?.name || ent.equipment?.[0]?.name || 'empty';
      const bearing = bearingLabel(dx, dz);

      let tags;
      if (category === 'hostile') {
        tags = [`${name} [hostile] at ${Math.round(dist)}m ${bearing}`];
        if (hp !== null && prev && prev.hp !== null && prev.hp !== hp) {
          tags.push(`hp ${prev.hp}->${hp}`);
        } else if (hp !== null) {
          tags.push(`hp ${hp}/20`);
        }
        tags.push(stateWord);
      } else if (category === 'villager') {
        tags = [`${name} at ${Math.round(dist)}m ${bearing}`, stateWord];
      } else if (category === 'item') {
        tags = [`${name} at ${Math.round(dist)}m ${bearing}`];
      } else {
        tags = [`${name} at ${Math.round(dist)}m ${bearing}`];
        if (hp !== null && prev && prev.hp !== null && prev.hp !== hp) {
          tags.push(`hp ${prev.hp}->${hp}`);
        } else if (hp !== null) {
          tags.push(`hp ${hp}/20`);
        }
        tags.push(`${stateWord} (${held})`);
      }
      if (hurtNames.has(name)) tags.push('hurt');
      if (swingNames.has(name)) tags.push('swing');

      const changed =
        !prev ||
        Math.abs(Math.round(dist) - Math.round(prev.dist)) >= 1 ||
        stateWord !== prev.stateWord ||
        hp !== prev.hp ||
        hurtNames.has(name) ||
        swingNames.has(name);

      if (changed || this.frames.length === 0 || category === 'villager' || category === 'hostile') {
        motion.push(tags.join(', '));
      }
      this.prevEntities.set(key, {
        x: ent.position.x,
        y: ent.position.y,
        z: ent.position.z,
        dist,
        hp,
        stateWord,
        ts: nowMs,
      });
    }
    this._lastHostiles = hostiles;

    const view = this._buildView(botPos, me.yaw || 0, landmarksMap);
    this.frames.push({ ts: nowMs, t_offset_s: 0.0, view, motion });
    while (this.frames.length > this.windowSize) {
      this.frames.shift();
    }
    return this.getFrames();
  }

  getFrames() {
    const n = this.frames.length;
    const stepSec = this.intervalMs / 1000.0;
    return this.frames.map((fr, idx) => ({
      t_offset_s: Number((-(n - 1 - idx) * stepSec).toFixed(1)),
      view: idx === 0 ? fr.view : null,
      motion: [...fr.motion],
    }));
  }

  // A decision may fall between timer ticks. Use actual relative times and the
  // most recent view, rather than representing a short turn as a full second.
  decisionFrames(nowMs) {
    if (!this._timer) this.start(nowMs);
    else this.sampleTick(nowMs);
    if (this.frames.at(-1)?.ts !== nowMs) throw Error('Missing Mineflayer frame');
    return this.frames.map((fr, i) => ({
      t_offset_s: Number(((fr.ts - nowMs) / 1000).toFixed(1)),
      view: i === this.frames.length - 1 ? fr.view : null,
      motion: [...fr.motion],
    }));
  }

  render() {
    return renderVisualFeed(this.getFrames(), this.intervalMs / 1000.0);
  }

  buildFocalLine() {
    const name = this.opts.focalName || this.bot?.username || 'P0';
    const role = this.opts.role || 'survival';
    const hp = Math.round(this.bot?.health ?? this.bot?.entity?.health ?? 20);
    const hunger = Math.round(this.bot?.food ?? 20);
    return `${name} (role=${role}, hp=${hp}/20, hunger=${hunger}/20)`;
  }

  inventoryCounts() {
    const invItems = typeof this.bot?.inventory?.items === 'function' ? this.bot.inventory.items() : [];
    const counts = {};
    for (const it of invItems || []) {
      if (!it || !it.name) continue;
      const k = String(it.name).replace(/^minecraft:/, '');
      counts[k] = (counts[k] || 0) + Number(it.count ?? 1);
    }
    return counts;
  }

  buildInventoryLine() {
    const parts = Object.entries(this.inventoryCounts())
      .filter(([, n]) => n > 0)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, n]) => `${k}=${n}`);
    return parts.length > 0 ? parts.join(', ') : 'empty';
  }

  visibleCrew() {
    const me = this.bot?.entity;
    const botPos = me?.position;
    if (!botPos) return [];
    const players = Object.values(this.bot.entities || {})
      .filter((ent) => ent && ent !== me && ent.position && classifyEntity(ent) === 'player')
      .sort((a, b) => String(a.username || a.name).localeCompare(String(b.username || b.name)));
    const entries = [];
    for (const pl of players) {
      const distance = Math.hypot(pl.position.x - botPos.x, pl.position.y - botPos.y, pl.position.z - botPos.z);
      if (distance > this.maxDist || !this._canSee(pl.position)) continue;
      const name = String(pl.username || pl.name || `P${pl.id}`);
      const role = this.crewRoles[name] || pl.role || 'crew';
      const hp = this._readEntityHp(pl, name);
      const heldName = pl.heldItem?.name || pl.equipment?.[0]?.name;
      const nearMob = this._lastHostiles.find(
        (m) => Math.hypot(m.pos.x - pl.position.x, m.pos.z - pl.position.z) <= 5.0
      );
      entries.push({name, role, hp, dist: Math.round(distance),
        held: heldName ? String(heldName).replace(/^minecraft:/, '') : null, nearby_hostile: nearMob?.name ?? null});
    }
    return entries.slice(0, this.maxVisibleEntities);
  }

  buildCrewLine() {
    return this.visibleCrew().map(({name, role, hp, dist, held, nearby_hostile}) => {
      const parts = [`role=${role}`, `hp=${hp ?? '?'}/20`, `dist=${dist}m`];
      if (held) parts.push(`holding=${held}`);
      if (nearby_hostile) parts.push(`nearby_hostile=${nearby_hostile}`);
      return `${name}(${parts.join(', ')})`;
    }).join('; ') || 'none';
  }

  renderObservation(opts, nowMs = Date.now()) {
    return formatObservationFrame({
      ...opts,
      chatLines: opts.chatLines || this.getChatLines(nowMs),
      visualFrames: this.getFrames(),
      intervalSec: this.intervalMs / 1000.0,
    });
  }

  buildObservationFromBot(nowMs = Date.now()) {
    if (this.frames.length === 0) {
      this.sampleTick(nowMs);
    }
    const { chestLabel, chestLine } = this.getChestSection(nowMs);
    return this.renderObservation(
      {
        focalLine: this.buildFocalLine(),
        inventoryLine: this.buildInventoryLine(),
        chestLabel,
        chestLine,
        crewLine: this.buildCrewLine(),
      },
      nowMs
    );
  }
}

function runSelfTest() {
  const bot = new EventEmitter();
  bot.username = 'P0';
  bot.health = 20;
  bot.food = 19;
  bot.entity = { id: 0, type: 'player', username: 'P0', position: { x: 0, y: 64, z: 0 }, yaw: 0 };
  bot.canSeeBlock = () => true;
  bot.inventory = {
    items: () => [{ name: 'torch', count: 5 }, { name: 'iron_sword', count: 1 }],
  };
  bot.findBlocks = () => [
    { x: 0, y: 64, z: -4 },
    { x: 8, y: 64, z: -8 },
  ];
  bot.blockAt = (pos) => {
    if (pos.x === 0 && pos.z === -4) return { name: 'chest' };
    if (pos.x === 8 && pos.z === -8) return { name: 'furnace' };
    return { name: 'stone' };
  };
  bot.scoreboard = {
    belowName: {
      itemsMap: {
        P2: { value: 20 },
        P3: { value: 12 },
      },
    },
  };
  bot.entities = {
    2: { id: 2, type: 'player', username: 'P2', role: 'builder', position: { x: 0, y: 64, z: -12 }, heldItem: null },
    3: { id: 3, type: 'player', username: 'P3', role: 'medic', position: { x: -6, y: 64, z: 0 }, heldItem: { name: 'stone_pickaxe' } },
    4: { id: 4, type: 'hostile', name: 'cave_spider', health: 12, position: { x: -6, y: 64, z: -3 } },
    5: { id: 5, type: 'orb', name: 'experience_orb', position: { x: -1, y: 64, z: -1 } },
    6: { id: 6, type: 'object', name: 'arrow', position: { x: 1, y: 64, z: -1 } },
  };

  const sampler = new VisuospatialSampler(bot, {
    intervalMs: 1000,
    windowSize: 3,
    staleChestSec: 1,
    landmarks: {
      ridge_gate: { x: 10, y: 64, z: -10 },
    },
  });

  sampler.recordChat('P4', 'doing the furnace plan. how many torches in the chest right now', 1000);
  sampler.sampleTick(1000);
  // Tick 2: P2 sprints toward chest, P3 takes damage, chest lid opens (unattributed)
  bot.entities[2].position.z = -6;
  bot.scoreboard.belowName.itemsMap.P3.value = 10;
  bot.emit('entityHurt', bot.entities[3]);
  bot.emit('chestLidMove', { position: { x: 0, y: 64, z: -4 } }, true);
  sampler.sampleTick(2000);

  // Tick 3: P2 reaches chest, P3 drops to 8 hp, chest lid closes
  bot.entities[2].position.z = -4;
  bot.scoreboard.belowName.itemsMap.P3.value = 8;
  bot.emit('chestLidMove', { position: { x: 0, y: 64, z: -4 } }, false);
  const frames = sampler.sampleTick(3000);

  // Before inspect -> Shared Chest (unverified)
  const obsUnverified = sampler.buildObservationFromBot(3000);
  if (!obsUnverified.includes('Shared Chest (unverified): unknown')) {
    throw new Error(`Expected unverified chest before inspect:\n${obsUnverified}`);
  }
  if (obsUnverified.includes('experience_orb') || obsUnverified.includes('arrow')) {
    throw new Error(`Noise entity leaked into observation:\n${obsUnverified}`);
  }
  if (!obsUnverified.includes('cave_spider [hostile]') || !obsUnverified.includes('nearby_hostile=cave_spider')) {
    throw new Error(`Expected cave_spider hostile detection in:\n${obsUnverified}`);
  }
  if (!obsUnverified.includes('furnace(') || !obsUnverified.includes('shared_chest(')) {
    throw new Error(`Expected dynamic findBlocks landmarks in:\n${obsUnverified}`);
  }

  // Record stale chest then fresh chest
  sampler.recordChestContents({ torch: 7 }, 1000);
  const obsStale = sampler.buildObservationFromBot(3000);
  if (!obsStale.includes('Shared Chest (not checked since 2s ago): torch=7')) {
    throw new Error(`Expected stale chest label in:\n${obsStale}`);
  }

  sampler.recordChestContents({ torch: 7 }, 5900);
  sampler.recordChat('P4', 'need exact, P0 you are last to open it', 5900);
  const obs2 = sampler.buildObservationFromBot(6000);
  sampler.stop();

  if (frames.length !== 3) throw new Error(`Expected 3 frames, got ${frames.length}`);
  if (!obs2.includes('[t-5.0s] P4:') || !obs2.includes('[t-0.1s] P4:')) {
    throw new Error(`Missing aged chat timestamps in:\n${obs2}`);
  }
  if (!obs2.includes('sprinting') || !obs2.includes('hp 10->8')) {
    throw new Error(`Missing expected motion/hp deltas in:\n${obs2}`);
  }
  if (!obs2.includes('Shared Chest: torch=7')) {
    throw new Error(`Expected fresh Shared Chest after inspect:\n${obs2}`);
  }
  if (obs2.includes('P2 opened') || obs2.includes('P2 shut')) {
    throw new Error(`Chest lid event should be unattributed:\n${obs2}`);
  }

  // Verify numeric chestLidMove, whisper listener, world.raycast occlusion, dropped item registry lookup, and scoreboards.hp fallback
  const rbot = new EventEmitter();
  rbot.username = 'P0';
  rbot.health = 20;
  rbot.food = 20;
  rbot.entity = { id: 0, type: 'player', username: 'P0', position: { x: 0, y: 64, z: 0 }, yaw: 0, eyeHeight: 1.62 };
  rbot.registry = { items: { 265: { name: 'iron_ingot' } } };
  rbot.scoreboards = { hp: { itemsMap: { P1: { value: 15 } } } };
  rbot.inventory = { items: () => [] };
  rbot.world = {
    raycast: (_origin, dir, _dist) => (dir.x < -0.5 ? { position: { x: -3, y: 65, z: 0 } } : null),
  };
  rbot.entities = {
    1: { id: 1, type: 'player', username: 'P1', position: { x: 0, y: 64, z: -5 }, equipment: [{ name: 'iron_pickaxe' }] },
    2: { id: 2, type: 'player', username: 'P2', position: { x: -10, y: 64, z: 0 } },
    3: { id: 3, type: 'object', name: 'item', position: { x: 2, y: 64, z: -2 }, metadata: { 8: { itemId: 265 } } },
  };
  const rsampler = new VisuospatialSampler(rbot, { intervalMs: 1000, windowSize: 3 });
  rbot.emit('chestLidMove', { position: { x: 0, y: 64, z: -4 } }, 2);
  rbot.emit('whisper', 'P1', 'quiet check');
  const rframes = rsampler.sampleTick(1000);
  const robs = rsampler.buildObservationFromBot(1000);
  rsampler.stop();
  if (!rframes[0].motion.some((m) => m.includes('lid=open'))) {
    throw new Error(`Expected numeric chestLidMove(2) to mark lid=open:\n${robs}`);
  }
  if (!robs.includes('[whisper] quiet check')) {
    throw new Error(`Expected whisper capture in observation:\n${robs}`);
  }
  if (!robs.includes('P1(role=crew, hp=15/20, dist=5m, holding=iron_pickaxe)')) {
    throw new Error(`Expected scoreboards.hp and equipment[0] in:\n${robs}`);
  }
  if (!robs.includes('dropped iron_ingot')) {
    throw new Error(`Expected numeric registry.items lookup in:\n${robs}`);
  }
  if (robs.includes('P2 at 10m')) {
    throw new Error(`Expected world.raycast wall occlusion to hide P2 in feed:\n${robs}`);
  }

  return { tool: 'visual_sampler', ok: true, frames: frames.length, obs2_chars: obs2.length };
}

if (require.main === module) {
  if (process.argv.includes('--self-test')) {
    const out = runSelfTest();
    process.stdout.write(`${JSON.stringify(out)}\n`);
    process.exit(0);
  }
  process.stderr.write('usage: node visual_sampler.js --self-test\n');
  process.exit(2);
}

module.exports = {
  VisuospatialSampler,
  renderVisualFeed,
  renderChatSection,
  formatObservationFrame,
  classifyMotion,
  classifyEntity,
  bearingLabel,
  egocentricLabel,
  HOSTILE_MOBS,
  IGNORED_ENTITY_NAMES,
  INTERACTABLE_BLOCKS,
};
