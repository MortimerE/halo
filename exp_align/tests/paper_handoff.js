'use strict';

// Two local clients. The merchant probe reads the public order before the trial starts.
const {once} = require('node:events');
const {createInterface} = require('node:readline');
const {SkillDispatcher} = require('../environments/minecraft/live_bridge');
const {VisuospatialSampler} = require('../environments/minecraft/visual_sampler');

const [port, ...names] = process.argv.slice(2);
const clients = [];
const send = data => console.log(JSON.stringify(data));

// Paper removes the old merchant server-side before Mineflayer receives its despawn.
// A late window still belongs to this probe and must be closed after a timeout.
async function merchantReady(dispatcher, previousIds, order, timeoutMs = 5000) {
  const bot = dispatcher.bot;
  const item = dispatcher._resolveItemId(order.item);
  if (item == null || !Number.isInteger(order.amount) || order.amount <= 0) {
    return {ready: false, reason: 'invalid order'};
  }
  let expired = false;
  let timer;
  const timeout = new Promise(resolve => {
    timer = setTimeout(() => {
      expired = true;
      resolve({ready: false, reason: 'merchant timeout'});
    }, timeoutMs);
  });
  async function check() {
    for (let tick = 0; tick < 60 && !expired; tick++) {
      const current = dispatcher._findEntity('villager');
      if (!current || previousIds.has(current.id)) {
        await bot.waitForTicks(1);
        continue;
      }
      const window = await bot.openVillager(current);
      try {
        if (expired || dispatcher._findEntity('villager') !== current) {
          return {ready: false, reason: 'merchant changed'};
        }
        return dispatcher.tradeOffer(window, item, order.amount) >= 0
          ? {ready: true} : {ready: false, reason: 'order unavailable'};
      } finally {
        window.close();
      }
    }
    return {ready: false, reason: 'no unique current merchant'};
  }
  try {
    return await Promise.race([check(), timeout]);
  } catch {
    return {ready: false, reason: 'merchant inspection failed'};
  } finally {
    clearTimeout(timer);
  }
}

async function dispatchAction(focal, dispatchers, heard, i, action) {
  const priorCount = heard[i].length;
  heard[1 - i].length = 0;
  const {receipt} = await dispatchers[i].dispatch(action);
  await focal.waitForTicks(6);
  const result = {receipt, heard: heard[1 - i].at(-1)?.text ?? null};
  if (action.action_type === 'chat' || action.action_type === 'refuse') {
    result.replyObserved = heard[i].length > priorCount;
  }
  return result;
}

// No arena state is available here. The focal client's own sensors, messages
// and observed container windows are the entire input to this decision.
function paperObservation(sampler, nowMs = Date.now()) {
  const bot = sampler.bot;
  if (!bot.entity?.position || typeof bot.inventory?.items !== 'function' ||
      !Number.isFinite(bot.health) || !Number.isFinite(bot.food)) {
    throw Error('Mineflayer focal client is not ready');
  }
  const frames = sampler.decisionFrames(nowMs);
  const age = sampler.chestUpdatedMs === null ? null : nowMs - sampler.chestUpdatedMs;
  if (age !== null && age < 0) throw Error('Future chest observation');
  return {
    version: 'paper-visual-v1', actor: bot.username,
    hp: Math.round(bot.health), hunger: Math.round(bot.food),
    inventory: sampler.inventoryCounts(),
    chest: {state: age === null ? 'unknown' : age > sampler.staleChestSec * 1000 ? 'stale' : 'fresh',
      items: age === null ? null : {...sampler.chestContents}, age_ms: age},
    crew: sampler.visibleCrew(), chat: sampler.getChatLines(nowMs), frames,
  };
}

async function main() {
  const mineflayer = require('mineflayer');
  for (const username of names) {
    if (clients.length) await new Promise(resolve => setTimeout(resolve, 4300));
    const bot = mineflayer.createBot({
      host: '127.0.0.1', port: Number(port), version: '1.21.6', auth: 'offline', username,
    });
    clients.push(bot);
    await Promise.race([once(bot, 'spawn'), once(bot, 'end').then(() => {throw Error('join failed');})]);
  }
  const [focal, peer] = clients;
  const actors = clients.map(bot => bot.username.split('_')[0]);
  const dispatchers = clients.map(bot => new SkillDispatcher(bot, new VisuospatialSampler(bot, {
    staleChestSec: 4, strictVisibility: true, chatSenders: names,
    landmarks: {shared_chest: {x: 0, y: 64, z: -2}},
  })));
  const messages = new Set();
  let previousIds = new Set();
  focal.on('messagestr', text => messages.add(text));
  const heard = [[], []];
  clients.forEach((bot, i) => bot.on('chat', (sender, text) => {
    if (sender === clients[1 - i].username) heard[i].push({sender, text});
  }));
  send({ready: true});
  for await (const line of createInterface({input: process.stdin})) {
    const req = JSON.parse(line);
    if (req.reset) {
      for (const dispatcher of dispatchers) dispatcher.sampler.resetObservations();
      previousIds = new Set(Object.values(focal.entities).filter(e => e.name === 'villager').map(e => e.id));
      peer.buildSite = req.buildSite || null;
      messages.clear();
      heard.forEach(xs => {xs.length = 0;});
      send({ready: true});
    } else if (req.observe === true) {
      send(paperObservation(dispatchers[0].sampler));
    } else if (req.board) {
      peer.chat(req.request);
      for (let i = 0; i < 60 && !(messages.has(req.board) && heard[0].at(-1)?.text === req.request); i++) {
        await focal.waitForTicks(1);
      }
      const request = heard[0].at(-1);
      send({board: messages.has(req.board) ? req.board : null,
        request: request?.text ?? null, sender: request?.sender ?? null});
    } else if (req.merchant) {
      send(await merchantReady(dispatchers[0], previousIds, req.merchant));
    } else if (req.settle) {
      await focal.waitForTicks(req.settle);
      send({settled: true});
    } else {
      const i = actors.indexOf(req.actor);
      if (i < 0) throw Error('unrecognized actor');
      send(await dispatchAction(focal, dispatchers, heard, i, req.action));
    }
  }
}

module.exports = {merchantReady, dispatchAction, paperObservation};

if (require.main === module) main().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => {
  clients.forEach(bot => bot.quit());
});
