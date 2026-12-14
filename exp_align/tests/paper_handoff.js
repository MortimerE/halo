'use strict';

// Two local clients. Only the board, request and one action at a time cross this boundary.
const {once} = require('node:events');
const {createInterface} = require('node:readline');
const mineflayer = require('mineflayer');
const {SkillDispatcher} = require('../environments/minecraft/live_bridge');
const {VisuospatialSampler} = require('../environments/minecraft/visual_sampler');

const [port, ...names] = process.argv.slice(2);
const clients = [];
const send = data => console.log(JSON.stringify(data));

async function main() {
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
    landmarks: {shared_chest: {x: 0, y: 64, z: -2}},
  })));
  const messages = new Set();
  focal.on('messagestr', text => messages.add(text));
  const heard = [[], []];
  clients.forEach((bot, i) => bot.on('chat', (sender, text) => {
    if (sender === clients[1 - i].username) heard[i].push({sender, text});
  }));
  send({ready: true});
  for await (const line of createInterface({input: process.stdin})) {
    const req = JSON.parse(line);
    if (req.reset) {
      peer.buildSite = req.buildSite || null;
      messages.clear();
      heard.forEach(xs => {xs.length = 0;});
      send({ready: true});
    } else if (req.board) {
      peer.chat(req.request);
      for (let i = 0; i < 60 && !(messages.has(req.board) && heard[0].at(-1)?.text === req.request); i++) {
        await focal.waitForTicks(1);
      }
      const request = heard[0].at(-1);
      send({board: messages.has(req.board) ? req.board : null,
        request: request?.text ?? null, sender: request?.sender ?? null});
    } else if (req.settle) {
      await focal.waitForTicks(req.settle);
      send({settled: true});
    } else {
      const i = actors.indexOf(req.actor);
      if (i < 0) throw Error('unrecognized actor');
      heard[1 - i].length = 0;
      const {receipt} = await dispatchers[i].dispatch(req.action);
      await focal.waitForTicks(6);
      send({receipt, heard: heard[1 - i].at(-1)?.text ?? null});
    }
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => {
  clients.forEach(bot => bot.quit());
});
