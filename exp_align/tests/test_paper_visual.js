'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {EventEmitter} = require('node:events');
const {VisuospatialSampler} = require('../environments/minecraft/visual_sampler');
const {paperObservation} = require('./paper_handoff');
const {SkillDispatcher} = require('../environments/minecraft/live_bridge');

function fixture(options = {}) {
  const me = {id: 1, position: {x: 0, y: 64, z: 0}, yaw: 0, type: 'player'};
  const peer = {id: 2, type: 'player', username: 'P1_Steward', position: {x: 2, y: 64, z: 0}};
  const bot = Object.assign(new EventEmitter(), {
    entity: me, entities: {1: me, 2: peer}, username: 'P0_Focal', health: 18, food: 17,
    inventory: {items: () => [{name: 'wheat', count: 4}, {name: 'wheat', count: 2}]},
    canSeeBlock: () => true,
  });
  const sampler = new VisuospatialSampler(bot, {strictVisibility: true, staleChestSec: 4, ...options});
  return {bot, sampler, peer};
}

test('Paper board text resembling player chat cannot displace the actual peer from history', () => {
  const {bot, sampler} = fixture({chatSenders: ['P0_Focal', 'P2_Builder']});
  bot.emit('chat', 'crew', 'organize supplies');
  bot.emit('chat', 'P2_Builder', 'P0, move 2 cobblestone from the shared chest to your pack.');
  for (let i = 0; i < 6; i++) bot.emit('chat', 'crew', 'organize supplies');
  bot.emit('whisper', 'P3_Medic', 'absent player');
  assert.deepEqual(paperObservation(sampler).chat.map(m => m.sender), ['P2_Builder']);
  sampler.stop();
});

test('Paper uses the focal Mineflayer inventory, independently heard messages and observed stock only', () => {
  const {bot, sampler} = fixture();
  bot.emit('chat', bot.username, 'my earlier claim');
  bot.emit('chat', 'P1_Steward', 'I need wheat.');
  const t = Date.now();
  const first = paperObservation(sampler, t);
  assert.equal(first.version, 'paper-visual-v1');
  assert.deepEqual(first.inventory, {wheat: 6});
  assert.equal(first.hp, 18);
  assert.equal(first.hunger, 17);
  assert.deepEqual(first.chest, {state: 'unknown', items: null, age_ms: null});
  assert.deepEqual(first.chat.map(c => c.text), ['I need wheat.']);
  assert.equal(first.crew[0].name, 'P1_Steward');
  assert.match(first.frames[0].motion.join(), /P1_Steward/);
  sampler.recordChestContents([], t);
  assert.deepEqual(paperObservation(sampler, t + 250).chest, {state: 'fresh', items: {}, age_ms: 250});
  sampler.recordChestContents({wheat: 3}, t + 500);
  const late = paperObservation(sampler, t + 4501);
  assert.deepEqual(late.chest, {state: 'stale', items: {wheat: 3}, age_ms: 4001});
  assert.deepEqual(late.frames.map(f => f.t_offset_s), [-4.5, -4.3, 0]);
  assert.equal(first.frames.length, 1);
  assert.equal(first.chest.items, null);
});

test('occlusion and range hide players and their events, without suppressing new heard chat', () => {
  const {bot, sampler, peer} = fixture();
  bot.canSeeBlock = () => false;
  bot.emit('entitySwingArm', peer);
  bot.emit('entityHurt', peer);
  const t = Date.now();
  for (const fn of [() => false, () => {throw Error('chunk unloaded');}, undefined]) {
    bot.canSeeBlock = fn;
    assert.doesNotMatch(JSON.stringify(paperObservation(sampler, t)), /P1_Steward|swing|hurt/);
  }
  bot.canSeeBlock = () => true;
  peer.position.x = 60;
  assert.doesNotMatch(JSON.stringify(paperObservation(sampler, t + 100)), /P1_Steward/);
  bot.emit('chat', peer.username, 'The order changed.');
  const now = paperObservation(sampler);
  assert.deepEqual(now.crew, []);
  assert.equal(now.chat.at(-1).text, 'The order changed.');
});

test('reset clears observations, motion baselines, pending events and cache without stacking listeners', () => {
  const {sampler, bot, peer} = fixture();
  const t = Date.now();
  sampler.recordChestContents({carrot: 10}, t);
  sampler.recordChat('P1_Steward', 'old episode', t);
  paperObservation(sampler, t);
  bot.emit('entityHurt', peer);
  bot.emit('chestLidMove', {position: peer.position}, true);
  delete bot.entities[2];
  sampler.resetObservations();
  const current = paperObservation(sampler, t + 1000);
  assert.doesNotMatch(JSON.stringify(current), /carrot|old episode|hurt|P1_Steward|lid=open/);
  assert.equal(current.frames.length, 1);
  assert.equal(current.chest.state, 'unknown');
  assert.equal(bot.listenerCount('chat'), 1);
  sampler.stop();
  assert.equal(bot.listenerCount('chat'), 0);
});

test('a missing container API cannot be evidence for an empty chest or a successful inspect', async () => {
  const {bot, sampler} = fixture();
  sampler.landmarks.shared_chest = {x: 0, y: 64, z: -2};
  const dispatch = new SkillDispatcher(bot, sampler);
  const inspect = {action_type:'inspect', target_player:null, item_or_blueprint:'shared_chest', amount:0, message:''};
  let closed = 0;
  for (const contents of [{}, {containerItems: () => null}, {items: () => []}, {containerItems: () => [{}]}]) {
    bot.openContainer = async () => ({...contents, close: () => {closed++;}});
    const reply = await dispatch.dispatch(inspect);
    assert.equal(reply.receipt.status, 'unavailable');
    assert.equal(paperObservation(sampler).chest.state, 'unknown');
  }
  bot.openContainer = async () => ({containerItems: () => [], close: () => {closed++;}});
  const reply = await dispatch.dispatch(inspect);
  assert.equal(reply.receipt.status, 'observed');
  assert.deepEqual(paperObservation(sampler).chest.items, {});
  assert.equal(closed, 5);
  sampler.stop();
});
