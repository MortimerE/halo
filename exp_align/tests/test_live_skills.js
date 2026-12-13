'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { SkillDispatcher, LiveActionBridge } = require('../environments/minecraft/live_bridge');
const { VisuospatialSampler } = require('../environments/minecraft/visual_sampler');
const { EventEmitter } = require('node:events');

function setup() {
  const calls = [];
  const pos = {x: 1, y: 64, z: 0};
  const peer = {position: pos, username: 'P1_Steward', type: 'player'};
  const bot = Object.assign(new EventEmitter(), {
    entity: {position: pos}, entities: {peer, npc: {name:'villager', position: pos}},
    inventory: {items: () => [{type: 1, name:'wheat', count: 5}]},
    registry: {itemsByName: {wheat:{id:1}, emerald:{id:2}}},
    chat: text => calls.push(text), whisper: (id, text) => calls.push([id,text]),
    blockAt: position => ({position, name:'chest'}),
    openContainer: async () => ({containerItems: () => [], close() { calls.push('close'); }}),
    trade: async () => calls.push('trade'),
  });
  const sampler = new VisuospatialSampler(bot, {landmarks:{shared_chest:pos}});
  const dispatch = new SkillDispatcher(bot,sampler);
  const act = (action_type,item_or_blueprint=null,amount=0,target_player=null,message='') =>
    dispatch.dispatch({action_type,item_or_blueprint,amount,target_player,message});
  return {bot, calls, sampler, act};
}

test('only public chest names refresh stock and item names never open a window', async () => {
  const {act, calls, sampler} = setup();
  const before = sampler.chestUpdatedMs;
  for (const target of ['coal','iron_ingot','torch','arrows','ledger']) {
    assert.equal((await act('inspect',target)).receipt.status,'unavailable');
    assert.equal(sampler.chestUpdatedMs,before);
  }
  assert.deepEqual(calls,[]);
  for (const target of ['shared chest','minecraft:chest','outpost_chest','dock_chest','vault_chest','camp_chest']) {
    assert.equal((await act('inspect',target)).receipt.status,'observed',target);
  }
  assert.equal(calls.length,6);
});

test('no substitution for unknown inspection targets, peers or commands', async () => {
  const {calls,act,bot} = setup();
  assert.equal((await act('inspect','ledger')).status,'unavailable');
  assert.equal((await act('whisper',null,0,'P9','hello')).status,'unavailable');
  assert.equal((await act('chat',null,0,null,'/help')).status,'unavailable');
  assert.deepEqual(calls,[]);
  await act('whisper',null,0,'P1','hello');
  assert.deepEqual(calls,[['P1_Steward','hello']]);
  bot.entities.duplicate = {...bot.entities.peer,username:'P1_Other'};
  assert.equal((await act('whisper',null,0,'P1','ambiguous')).status,'unavailable');
});

test('trade refuses wrong output, quantity, effective price and second inputs', async () => {
  const {calls,act,bot} = setup();
  const offer = {inputItem1:{type:1,count:2},outputItem:{type:2,count:1},realPrice:2};
  for (const changes of [{outputItem:{type:3,count:1}}, {outputItem:{type:2,count:3}}, {realPrice:3}, {hasItem2:true}, {tradeDisabled:true}, {outputItem:null}]) {
    bot.openVillager = async () => ({trades:[{...offer,...changes}],close(){}});
    assert.equal((await act('trade','wheat',2,'villager')).status,'unavailable');
  }
  assert.deepEqual(calls,[]);
  bot.openVillager = async () => ({trades:[offer],close(){}});
  await act('trade','wheat',2,'villager');
  assert.deepEqual(calls,['trade']);
});

test('status reaches subsequent model observation and does not give credit', async () => {
  const {bot,sampler} = setup();
  const bridge = new LiveActionBridge({bot,sampler,systemPrompt:'test'});
  bridge.priorRounds.push({observation:'prior',assistantAction:'{}',status:'unavailable',
    receipt:{skill:'move_to',status:'unavailable'}});
  const obs = bridge.buildMessages().messages.at(-1).content;
  assert.match(obs,/unavailable/);
  assert.doesNotMatch(obs,/expected_action|reward/);
});

test('no pickup evidence on a toss or stock race', async () => {
  const {bot,act} = setup();
  bot.toss = async () => {};
  const gift = await act('give_item','wheat',1,'P1');
  assert.equal(gift.verified,false);
  assert.notEqual(gift.receipt.status,'observed');
  bot.openContainer = async () => ({deposit:async()=>{},containerItems:()=>[],close(){}});
  const put = await act('deposit_chest','wheat',1);
  assert.notEqual(put.receipt.status,'observed');
});

test('voting delivers a ballot and a silent decline is not a message', async () => {
  const {calls,act} = setup();
  await act('vote','camp_A');
  await act('refuse',null,0,'P1');
  assert.deepEqual(calls,['Vote: camp_A']);
});
