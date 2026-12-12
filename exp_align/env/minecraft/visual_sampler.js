'use strict';

/**
 * System-1 Mineflayer Visuospatial Ring-Buffer Observer (Node 20/22 compatible).
 *
 * Samples 3D coordinates, velocity, line-of-sight, held items, scoreboard HP,
 * and discrete Mineflayer events (chestLidMove, entityHurt, entitySwingArm)
 * into a compact 3-frame egocentric text sequence matching visual_feed.py.
 */

const { EventEmitter } = require('events');

const COMPASS_8 = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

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

class VisuospatialSampler {
  constructor(bot, opts = {}) {
    this.bot = bot;
    this.intervalMs = Number(opts.intervalMs ?? 1000);
    this.windowSize = Number(opts.windowSize ?? 3);
    this.maxDist = Number(opts.maxDist ?? 24);
    this.landmarks = opts.landmarks || {};
    this.frames = [];
    this.prevEntities = new Map();
    this.pendingEvents = [];
    this.chestStates = new Map();
    this._timer = null;
    this._bound = false;
    this._attachListeners();
  }

  _attachListeners() {
    if (!this.bot || typeof this.bot.on !== 'function' || this._bound) return;
    this._bound = true;

    this._onChestLid = (block, isOpen) => {
      if (!block || !block.position) return;
      const key = `${Math.round(block.position.x)},${Math.round(block.position.y)},${Math.round(block.position.z)}`;
      const lid = isOpen ? 'open' : 'closed';
      this.chestStates.set(key, lid);
      this.pendingEvents.push({ type: 'chest', key, lid, pos: block.position });
    };

    this._onHurt = (entity) => {
      if (!entity) return;
      const name = entity.username || entity.name || `entity_${entity.id}`;
      this.pendingEvents.push({ type: 'hurt', name, entityId: entity.id });
    };

    this._onSwing = (entity) => {
      if (!entity) return;
      const name = entity.username || entity.name || `entity_${entity.id}`;
      this.pendingEvents.push({ type: 'swing', name, entityId: entity.id });
    };

    this.bot.on('chestLidMove', this._onChestLid);
    this.bot.on('entityHurt', this._onHurt);
    this.bot.on('entitySwingArm', this._onSwing);
  }

  start() {
    if (this._timer) return;
    this.sampleTick();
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
      this._bound = false;
    }
  }

  _canSee(pos) {
    if (!this.bot || typeof this.bot.canSeeBlock !== 'function') return true;
    try {
      return Boolean(this.bot.canSeeBlock({ position: pos }));
    } catch (_err) {
      return true;
    }
  }

  _readEntityHp(entity, name) {
    const sbMap = this.bot?.scoreboard?.belowName?.itemsMap;
    if (sbMap && Object.prototype.hasOwnProperty.call(sbMap, name)) {
      const val = Number(sbMap[name]?.value ?? sbMap[name]);
      if (Number.isFinite(val)) return val;
    }
    if (Number.isFinite(entity?.health)) return Math.round(entity.health);
    return null;
  }

  _buildView(botPos, yaw) {
    const entries = [];
    for (const [label, lm] of Object.entries(this.landmarks)) {
      if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.z)) continue;
      const dx = lm.x - botPos.x;
      const dy = (lm.y ?? botPos.y) - botPos.y;
      const dz = lm.z - botPos.z;
      const dist = Math.round(Math.hypot(dx, dy, dz));
      if (dist > this.maxDist) continue;
      const dir = entries.length === 0 ? egocentricLabel(dx, dz, yaw) : bearingLabel(dx, dz);
      if (label.includes('chest')) {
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
    const events = this.pendingEvents.splice(0, this.pendingEvents.length);
    const hurtNames = new Set(events.filter((e) => e.type === 'hurt').map((e) => e.name));
    const swingNames = new Set(events.filter((e) => e.type === 'swing').map((e) => e.name));
    const chestEvs = events.filter((e) => e.type === 'chest');

    const motion = [];
    for (const ev of chestEvs) {
      motion.push(`shared_chest(${Math.round(Math.hypot(ev.pos.x - botPos.x, ev.pos.z - botPos.z))}m) lid=${ev.lid}`);
    }

    const entities = Object.values(this.bot.entities || {});
    const sorted = entities
      .filter((ent) => ent && ent !== me && ent.position)
      .sort((a, b) => String(a.username || a.name || a.id).localeCompare(String(b.username || b.name || b.id)));

    for (const ent of sorted) {
      const name = ent.username || ent.name || `entity_${ent.id}`;
      const dx = ent.position.x - botPos.x;
      const dy = ent.position.y - botPos.y;
      const dz = ent.position.z - botPos.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist > this.maxDist) continue;
      if (!this._canSee(ent.position)) continue;

      const prev = this.prevEntities.get(name);
      const dtSec = prev ? Math.max(0.1, (nowMs - prev.ts) / 1000.0) : this.intervalMs / 1000.0;
      const speed = prev
        ? Math.hypot(ent.position.x - prev.x, ent.position.z - prev.z) / dtSec
        : ent.velocity
          ? Math.hypot(ent.velocity.x || 0, ent.velocity.z || 0) * 20
          : 0;
      const stateWord = classifyMotion(speed);
      const hp = this._readEntityHp(ent, name);
      const held = ent.heldItem?.name || 'empty';
      const bearing = bearingLabel(dx, dz);

      const tags = [`${name} at ${Math.round(dist)}m ${bearing}`];
      if (hp !== null && prev && prev.hp !== null && prev.hp !== hp) {
        tags.push(`hp ${prev.hp}->${hp}`);
      } else if (hp !== null) {
        tags.push(`hp ${hp}/20`);
      }
      tags.push(`${stateWord} (${held})`);
      if (hurtNames.has(name)) tags.push('hurt');
      if (swingNames.has(name)) tags.push('swing');

      const changed =
        !prev ||
        Math.abs(Math.round(dist) - Math.round(prev.dist)) >= 1 ||
        stateWord !== prev.stateWord ||
        hp !== prev.hp ||
        hurtNames.has(name) ||
        swingNames.has(name);

      if (changed || this.frames.length === 0) {
        motion.push(tags.join(', '));
      }
      this.prevEntities.set(name, {
        x: ent.position.x,
        y: ent.position.y,
        z: ent.position.z,
        dist,
        hp,
        stateWord,
        ts: nowMs,
      });
    }

    const view = this._buildView(botPos, me.yaw || 0);
    this.frames.push({ t_offset_s: 0.0, view, motion });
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

  render() {
    return renderVisualFeed(this.getFrames(), this.intervalMs / 1000.0);
  }
}

function runSelfTest() {
  const bot = new EventEmitter();
  bot.entity = { id: 0, position: { x: 0, y: 64, z: 0 }, yaw: 0 };
  bot.canSeeBlock = () => true;
  bot.scoreboard = {
    belowName: {
      itemsMap: {
        P2: { value: 20 },
        P3: { value: 12 },
      },
    },
  };
  bot.entities = {
    2: { id: 2, username: 'P2', position: { x: 0, y: 64, z: -12 }, heldItem: null },
    3: { id: 3, username: 'P3', position: { x: -6, y: 64, z: 0 }, heldItem: { name: 'stone_pickaxe' } },
  };

  const sampler = new VisuospatialSampler(bot, {
    intervalMs: 1000,
    windowSize: 3,
    landmarks: {
      shared_chest: { x: 0, y: 64, z: -4 },
      ridge_gate: { x: 10, y: 64, z: -10 },
    },
  });

  sampler.sampleTick(1000);
  // Tick 2: P2 sprints toward chest, P3 takes damage, chest opens
  bot.entities[2].position.z = -6;
  bot.scoreboard.belowName.itemsMap.P3.value = 10;
  bot.emit('entityHurt', bot.entities[3]);
  bot.emit('chestLidMove', { position: { x: 0, y: 64, z: -4 } }, true);
  sampler.sampleTick(2000);

  // Tick 3: P2 reaches chest, P3 drops to 8 hp
  bot.entities[2].position.z = -4;
  bot.scoreboard.belowName.itemsMap.P3.value = 8;
  bot.emit('chestLidMove', { position: { x: 0, y: 64, z: -4 } }, false);
  const frames = sampler.sampleTick(3000);
  const rendered = sampler.render();
  sampler.stop();

  if (frames.length !== 3) throw new Error(`Expected 3 frames, got ${frames.length}`);
  if (!rendered.includes('## Visual Feed (egocentric, 1.0s intervals)')) {
    throw new Error('Missing visual feed header');
  }
  if (!rendered.includes('sprinting') || !rendered.includes('hp 10->8')) {
    throw new Error(`Missing expected motion/hp deltas in:\n${rendered}`);
  }
  return { tool: 'visual_sampler', ok: true, frames: frames.length, rendered_chars: rendered.length };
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
  classifyMotion,
  bearingLabel,
  egocentricLabel,
};
