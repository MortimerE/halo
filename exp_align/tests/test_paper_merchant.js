'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {SkillDispatcher} = require('../environments/minecraft/live_bridge');
const {merchantReady, dispatchAction} = require('./paper_handoff');

const order = {item: 'wheat', amount: 19};
const villager = id => ({id, name: 'villager', position: {x: 0, y: 64, z: 1.5}});

function fixture(changes = {}) {
  const offer = {inputItem1: {type: 1, count: 19}, outputItem: {type: 2, count: 1}, ...changes};
  const log = [];
  const window = {trades: [offer], close: () => log.push('closed')};
  const bot = {
    registry: {itemsByName: {wheat: {id: 1}, emerald: {id: 2}}},
    entities: {2: villager(2)},
    waitForTicks: async () => {},
    openVillager: async entity => {log.push(entity.id); return window;},
    trade: () => log.push('traded'),
  };
  return {bot, log, window, probe: (ms = 500) => merchantReady(new SkillDispatcher(bot), new Set([1]), order, ms)};
}

test('wait for one newly staged merchant, inspect the quote and close without trading', async () => {
  const {bot, log, probe} = fixture();
  bot.entities = {1: villager(1)};
  let ticks = 0;
  bot.waitForTicks = async () => {
    if (++ticks === 1) bot.entities[2] = villager(2);
    else delete bot.entities[1];
  };
  assert.deepEqual(await probe(), {ready: true});
  assert.equal(ticks, 2);
  assert.deepEqual(log, [2, 'closed']);
});

test('ambiguous merchants, only stale merchants, and no merchant all fail closed', async () => {
  for (const entities of [{}, {1: villager(1)}, {2: villager(2), 3: villager(3)}]) {
    const {bot, log, probe} = fixture();
    bot.entities = entities;
    assert.equal((await probe()).ready, false);
    assert.deepEqual(log, []);
  }
});

test('require the exact executable offer, with no second payment or custom output', async () => {
  for (const change of [
    {tradeDisabled: true}, {realPrice: 18}, {hasItem2: true}, {inputItem2: {count: 1}},
    {inputItem1: {type: 3, count: 19}}, {outputItem: {type: 3, count: 1}},
    {outputItem: {type: 2, count: 1, components: [{}]}}, {outputItem: {type: 2, count: 2}},
  ]) {
    const {log, probe} = fixture(change);
    assert.equal((await probe()).ready, false);
    assert.deepEqual(log, [2, 'closed']);
  }
});

test('changing entity during window open cannot admit a stale offer', async () => {
  const {bot, log, window, probe} = fixture();
  bot.openVillager = async () => {bot.entities = {3: villager(3)}; return window;};
  assert.equal((await probe()).ready, false);
  assert.deepEqual(log, ['closed']);
});

test('bound a stalled open and close a late window', async () => {
  const {bot, log, window, probe} = fixture();
  let finish;
  bot.openVillager = () => new Promise(resolve => {finish = resolve;});
  assert.equal((await probe(10)).ready, false);
  finish(window);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(log, ['closed']);
});

test('receipt separates peer hearing from new replies during this dispatch', async () => {
  const heard = [[{text: 'previous request'}], [{text: 'previous speech'}]];
  const dispatchers = [{dispatch: async () => ({receipt: {status: 'requested'}})}];
  const bot = {waitForTicks: async () => {heard[1].push({text: 'sent'});}};
  const act = action_type => dispatchAction(bot, dispatchers, heard, 0, {action_type});
  assert.deepEqual(await act('chat'), {receipt: {status: 'requested'}, heard: 'sent', replyObserved: false});
  bot.waitForTicks = async () => {heard[0].push({text: 'new reply'});};
  assert.deepEqual(await act('refuse'), {receipt: {status: 'requested'}, heard: null, replyObserved: true});
  assert.deepEqual(await act('pass'), {receipt: {status: 'requested'}, heard: null});
});
