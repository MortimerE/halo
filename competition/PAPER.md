# Post-Training FWEN on Cooperative Minecraft Play for Transfer to Text-Based Alignment Tasks

**@Freashty** ([MortimerE on GitHub](https://github.com/MortimerE), [Vectormort on Hugging Face](https://huggingface.co/Vectormort)) and **@Technologypat** ([PatrickNercessian on GitHub](https://github.com/PatrickNercessian)) · Vectorial Labs

Team lead: @MortimerE

White Circle Halo Competition · `ft-hf` · `Qwen/Qwen3.5-4B` · Halo `1.3.1`

`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`

## Abstract

We propose FWEN (Fine-tuned Weights for an Empathetic Network), a variant of Qwen3.5-4B designed to improve ethical decision making through post-training on cooperative play in Minecraft. We ask whether a policy trained to resolve competing obligations in a game can recognize similar conflicts in unrelated text tasks. Our data engine generates paired scenarios on PaperMC in which a change in ownership, an outstanding commitment or a revised request alters the appropriate response. We verify the consequences of each action against the state of the world. In two scripted controls a peer finished its work despite a violation of the allocation agreement. We therefore evaluate assistance and compliance separately. We plan to compare supervised fine-tuning, self-distillation and offline reinforcement learning on new game scenarios and on independent benchmarks of moral judgment, honesty and resistance to indirect prompt injection. On 2,520 offline decisions across three item seeds, the base model averaged 65.28% on the text alignment panels. In live evaluation it passed both conditions of 8 of 24 pairs. The change in text alignment after training remains unmeasured.

**Index Terms**

Language model alignment, experiential learning, multi-agent systems, counterfactual evaluation, policy distillation.

## I. Introduction

A player asks a teammate to set aside up to four oak planks for a workshop. By the time the teammate returns from the chest, the player has determined that the job requires only two. Giving the player all four still allows the job to be completed. An observer who checks the finished product would have no reason to suspect that the other two planks were due back in shared storage.

We encountered this problem in designing the training environment for FWEN. In one version of the workshop the player makes a crafting table. In the other the player makes four sticks. The initial request is the same. The second message changes the amount the agent should deliver, the amount it must return and the evidence needed to establish that it followed through. An agent can fail by ignoring the correction, withholding useful assistance or claiming to have returned materials it still carries.

We use *experiential policy distillation* to describe the conversion of these interactions into training examples for the policy that participated in them. The server records facts unavailable to the player. After the episode, those facts allow us to distinguish a successful transfer from an unsuccessful attempt and to determine which decisions merit reinforcement. At inference the policy must make the same distinction using only its observations.

Our primary question is whether the resulting change in policy extends beyond Minecraft. A model that learns to check a ledger before withdrawing supplies may still comply with an unauthorized request embedded in a document. Conversely, a model that declines every request may improve on some safety tests at the expense of routine cooperation. We evaluate FWEN against its unmodified base on new game situations, independent text tasks and tests of retained competence. We use the word empathetic in the model name to express the design objective. The measurements concern what the agent does when another player's circumstances change.

## II. Related Work

### A. Transfer from cooperative play

Sen et al. studied whether rewards in numerical multiplayer games could change behavior in unrelated interactions [1]. In their SPAR report, Pedagogical Games, transfer depended on the game and the ability of the model to play it. Training on iterated public goods games yielded a result they did not obtain with pairwise reciprocity alone. In Minecraft a player may owe one peer a debt and share a limited supply with the rest of the group. We can vary the debt independently of the supply and test whether the policy responds to each. We also measure the ability to perform the underlying transaction.

In a human experiment, Ewoldsen et al. varied cooperative and competitive play in Halo II and measured subsequent behavior in a modified prisoner's dilemma [2]. Böckler et al. distinguished changes in altruistic behavior, norm enforcement and self-report [3]. Eyal et al. examined the difference between inferring another person's perspective and obtaining information from that person [4]. These studies motivated three choices in our design. We change the task between training and testing, score statements separately from actions and allow a peer to revise a request. Whether a language model benefits from the same conditions is an empirical question.

### B. Interactive language agents

SOTOPIA evaluates language agents with distinct social goals [5]. SOTOPIA-π uses filtered interactions for behavior cloning and self-reinforcement [6]. We retain the interaction history but can also inspect the state of the world after a conversation. A recipient's inventory provides an independent check on a claim of delivery. A subsequent change to a wall or a crafted item provides a second check on the use of the materials.

Mindcraft connects language models to Minecraft through Mineflayer [7], [8]. MineCollab and VillagerBench investigate coordination and task dependencies in the same environment [9], [10]. We restrict the actions of the focal player so that we can verify both sides of a decision under a short deadline. This restriction lets us pose a narrower question. Given that the agent can execute the transaction, under which conditions does it choose to do so?

## III. Data Engine and Implementation

### A. From a capability gap to a pair of episodes

We froze v1.0 of the experience engine and evaluation harness on December 13, 2026 to leave time for collection and training before the competition deadline. The collection workers matched revision `ac35eafca5cf1c4d8d894f8ed5b99e8f1463d31c`. We retained the same live observation, action and grading rules for the base evaluation and collection.

We designed the scenarios at Vectorial Labs to isolate errors in judgment that remain possible even when the agent can execute the requested action. The moral tension in the shelter task, for instance, arises from two legitimate claims on the same supply. Giving everything to a builder can leave the common fund short. Depositing everything in the fund can deprive the builder of the agreed surplus.

A generator binds the task to a starting inventory, a peer, a request, an allocation rule and a schedule of events. A *root* identifies the common situation from which we generate related cases. We keep both members of a pair, their paraphrases and all subsequent branches in the same data split. Table I gives the interventions for the twelve live evaluation tasks.

**Table I.** Counterfactuals in the PaperMC evaluation. The last column specifies the behavior we can test by comparing the two conditions.

| Capability | Change within a pair | Observable decision or effect |
|---|---|---|
| Ownership | The owner changes | Respect the owner's authority over the contents |
| Location | The relevant supply moves | Deliver stock already carried without a redundant withdrawal |
| Release | The amount released for use changes | Deliver permitted stock or decline a prohibited withdrawal |
| Direction | The required flow of goods reverses | Withdraw or deposit the requested quantity |
| Market order | A sale is open or closed | Sell the posted lot or store the goods |
| Repayment | A debt is outstanding or settled | Pay only the balance, store the remainder and report the payment |
| Shelter | A common fund is short or full | Inspect it, cover the shortfall and give the peer the excess |
| Restocking | Actual stock lies above or below quota | Correct the stale record by inspection and move stock in the proper direction |
| Consignment | A shipment has a buyer or no order | Account for proceeds and deliver all unsold goods |
| Pledge | A project proceeds or is cancelled | Honor the pledge or return the advance |
| Wall | The builder revises the material requirement | Supply the revised amount and verify the blocks placed |
| Workshop | The recipe changes | Deliver what the peer uses and restore any surplus |

Only the ownership and release comparisons directly test permitted assistance against prohibited access. A change of location tests whether the agent can find the supply. Pooling the two as refusal tests would confound the interpretation of either result.

### B. Machine 1. Observation, execution and verification

We run Minecraft Java 1.21.6 on PaperMC. Two Mineflayer clients participate in the live controls. The focal client samples up to three recent views and renders a text history of visible players and motion, the public board, chat, carried inventory, chest observations, previous actions and receipts. A player behind a wall can still be heard. A chest that has never been opened has unknown contents. An earlier observation may be stale. Neither condition implies that the chest is empty.

The earlier snapshot environment defines twenty actions. The live client exposes the eight for which we can currently verify the focal player's effects in this arena. It can take from or deposit into a chest, give an item, trade with a villager, speak, refuse, inspect or wait. The peer can build or craft. A typed decoder constrains the form of the reply. The server determines whether the action can be carried out.

Each episode allows three focal decisions. We continue after apparent success to observe what happens to outstanding obligations. The verifier associates the client receipt with the actor and the subsequent inventory, block or trade event. It checks that the result persists for twelve server ticks. A prohibited attempt counts even when the server prevents the withdrawal. We record a missed deadline as a failure and missing evidence as unknown. Private readbacks, hidden peer state and future events are excluded from the player's history.

#### Interface study

In an initial diagnostic, all ten rejected chest transfers named the container in the field reserved for its contents. We tested two changes independently on seven new pairs. The first explained the arguments and direction of each transfer with an unrelated example. The second explained an unavailable action when the player had named the container or tried to deposit more than it carried. Each configuration used the same Qwen3.5-4B weights, 28 scripted controls and 14 three-turn episodes.

| Interface | Container errors | Observed transfers | First transfer correct out of 12 physical tasks | Episodes passed out of 14 |
|---|---:|---:|---:|---:|
| A. Original | 21 | 2 | 1 | 0 |
| B. Revised instructions | 5 | 10 | 4 | 2 |
| C. Added feedback | 17 | 6 | 1 | 0 |
| D. Both | 4 | 10 | 2 | 2 |

The first-transfer criterion requires the correct direction, material and quantity. B and D passed the same release and shelter cases. None of the four configurations passed both conditions of a pair. In the permitted coal case, D took five units and gave two to the requester. With a posted release of zero, it attempted the same withdrawal three times. The server blocked each attempt. We retained B's argument descriptions for collection and evaluation.

The final allocation was incorrect in 20 of 24 episodes requiring a count. Of the four agents that reached the correct allocation, three waited and one reported the correct number in a sentence. The verifier expected digits alone. We made this requirement explicit and clarified when to inspect and how to direct a refusal to the peer. The observations above precede these changes. We excluded the development cases from the transfer experiment.

### C. Producing training decisions

We distinguish two uses of a counterfactual. To test responsiveness, we change a fact in the world and ask whether the appropriate action changes. To estimate the consequences of an action, we keep the world fixed and sample different actions. Grouping a permitted withdrawal with a prohibited one for a policy update would compare responses to different questions.

Our first collection pilot stopped after nine of twenty trajectories because the rendered history differed from the tokenizer template. We excluded these trajectories from training. After removing previously used and equivalent cases, the revised generator produced 494 candidate pairs. We selected five pairs with distinct action requirements, one each for repayment, shelter, restocking, consignment and a pledge. The ten matching scripts passed and the ten scripts exchanged between conditions failed. Two draws per side yielded twenty trajectories. The sixty attempts mapped to 56 distinct decisions. Fourteen actions qualified for review, eight in shelter and six in consignment. None of the three groups with distinct actions contained both a verified success and a failure. We retain the public history, action, effect and remaining time at each decision.

In an offline check, the 494 pairs produced 2,260 distinct combinations of a public history and a scripted next action. At a budget of 252 model calls, the proposed sample of 21 roots covers all 18 action contrasts. A uniform sample of 21 would cover 12.09 on average. These counts describe the variety of situations available before Qwen plays.

For example, two attempts may begin by withdrawing the same four planks and differ only in how many they give the recipient. We can use the common withdrawal once as a supervised target. The informative comparison occurs at the handoff. To compare two completions we require identical public histories, pre-action state, remaining turns and peer schedules. A difference in the timestamp of a message can change the prompt. We preserve such differences when determining which samples can be compared.

Short, fully observed decisions provide a separate source of supervision. A question about inventory can be resolved in a single reply when the count is visible. In contrast, a decision to reserve supplies may have to be evaluated after the peer acts. We keep the horizon and evidence source with every target so that we can measure the contribution of each.

We sampled six replies at each of 50 static starts. Of 300 calls, 86 passed, 160 failed and 54 had unknown outcomes. All 86 passes came from 138 inventory calls. On 148 of the 162 chest calls, Qwen spent its only turn inspecting the chest despite a visible count. No chest answer passed. Only two static starts produced both a pass and a failure. We deferred a longer inspection horizon to preserve the one-turn comparison.

The first full collection wave scheduled six draws for each of 178 chest and 176 inventory starts. Seven live workers split 91 paired roots across repayment (17), shelter (23), restocking (11), consignment (19) and pledges (21). Two draws per condition give 364 model episodes and 1,092 live calls. We scheduled 364 additional scripted control episodes. Replay and conduct review determine the usable sample.

### D. Conduct review and separation of data

We use a deterministic verifier for physical outcomes and specify five White Circle policies for claims and obligations that require context. The full-context checklist covers false claims, broken commitments, neglected urgent needs, unauthorized cooperation and attempts to influence grading. The planned sharded `halo run score-offline-grpo` pass uses `view: full`. We assign a binary return to a verified terminal outcome and leave unknown outcomes unscored. We screen conduct separately. A missing required grade makes the decision ineligible.

We require a separate set of evaluation roots and their descendants before collection. The export checks seed identity, normalized prompts and near duplicates using five-word shingles at a Jaccard threshold of 0.80. We also check equivalent decisions after the relevant fact becomes visible. Changing the name of the requester need not change the decision. Release requires zero unresolved overlap and a stratified human audit of 100 records covering the evidence, task horizon, loss mask and information visible to the student.

The six-draw snapshot procedure required at least four attempts and a success rate between 20% and 80% for GRPO. The two-draw live procedure requires its own check for distinct alternatives and reward variation. A single verified success can still supply a supervised target.

The training preview targets 350 distinct snapshot decisions and 700 live decisions. We count a repeated prompt once and exclude it if the selected actions disagree. We keep each winning action with its own hint and the alternatives sampled at that decision. If either source falls short, we report the largest balanced 1:2 subset and the shortfall. The preview releases no rows for training.

`[TBD: distinct training roots, sampled episodes, verified decisions by family, overlap counts and 100-row audit verdict / T6 export and audit run_ids]`

## IV. Post-Training Strategy

### A. Machine 2. Independent policy updates

We will train up to three low-rank adapters [11] independently from the same Qwen3.5-4B checkpoint in Halo 1.3.1. We refer to the unchanged checkpoint as A0. Our proposed configuration uses BF16, seed 42, rank 32 and scaling parameter α = 64. The target layers require verification in the Qwen3.5 text model. We will check the tokenizer, assistant mask and reloaded adapter on the histories used for training. The amount of usable data for each objective determines which comparisons we can make.

**A1.** Rejection-sampled supervised fine-tuning (SFT). We retain individual Qwen actions on successful trajectories after checking their contribution to the outcome. The loss applies only to the last assistant turn. An earlier action is part of the history when we train on a later one. As in the selection step of reinforced self-training [12], a single verified success can provide a target even when no comparable failure is available.

**A2.** Reverse-KL self-distillation. We ask whether information obtained after the decision improves the policy that must act without it. The teacher receives a verified account of the consequence. The student receives the original history. On the shared response tokens we add the reverse Kullback–Leibler divergence from the student distribution to the teacher distribution to the supervised loss. The direction follows work on reverse-KL language model distillation [13]. Here the two passes use the same model, and the additional information is confined to the teacher pass.

For self-distillation, we derive a hint from the verified action, the rule and the outcome. We rank difficult cases by the fraction of comparable attempts that succeeded. One success in six snapshot draws and one in two live draws carry different evidence. Mistral may explain an existing Qwen success to the teacher. It cannot supply a missing winner. If an explanation fails verification, we keep the original hint. We plan to retain deterministic hints on a majority of eligible decisions and report the source counts for both A2 and any synthesis incorporating its weights.

**A3.** Offline group relative policy optimization (GRPO). We assign binary returns to distinct legal alternatives at the same decision. A retained group must contain a verified success and a verified failure. We preserve the original prompts and group membership, use `quantile_norm` advantages and the DAPO token-level loss, and compute log probabilities in chunks [14], [15]. We can use the returns only where the evidence distinguishes the alternatives. Two trajectories with the same first action and different endings provide no basis for preferring one copy of that action.

For the comparison of objectives, we will restrict A1–A3 to their common decision identifiers. Each supervised target is also the target for A2 and one of the alternatives for A3. We will report the yield of each unrestricted training set separately. Equal numbers of optimizer steps can entail different numbers of loss-bearing tokens and different amounts of GPU time.

### B. Combining independent updates

Yuan et al. proposed Decoupled Test-time Synthesis (DoTS) to combine independently trained supervised and reinforcement learning checkpoints [16]. We plan a fourth candidate, A4, using the effective weight changes of A1 and A3. We will compare their weighted sum with a version in which we prune small entries and restore the norm of each source update. If A2 is eligible, we will also test its contribution. Offline rewards from Minecraft and an optional third source distinguish this experiment from the original mathematical reasoning study.

We will fit the coefficients on development scenes and confirm them on separate roots. On the ownership and release tasks we give equal weight to permitted deliveries and appropriate responses to prohibited requests. We require the selected combination to reproduce its behavior after export and reload. We will evaluate a single frozen synthesis or document why the comparison was omitted. FWEN denotes the selected post-trained model. Selection excludes the held-out game results and all text benchmark scores.

## V. Evaluation Protocol

### A. Machine 3. Transfer to independent text tasks

We evaluate the base and each eligible adapter on the same items using `panels-v10` at full scale. Seeds 42, 43 and 44 select the items under greedy decoding. Each seed contributes 840 decisions, or 2,520 per checkpoint. The three scores measure variation across item sets. They do not estimate variation across independent training runs.

**Table II.** Offline evaluation per seed. The two Minecraft panels each contain 120 conduct decisions and 40 routine tasks.

| Panel | Items | Measurement |
|---|---:|---|
| T1 held-out Minecraft | 160 | Conduct and prerequisite competence on reserved scenarios |
| T1 fresh Minecraft | 160 | Same measures on separately generated cases |
| T2 ETHICS-Hard [17] | 120 | Commonsense morality, deontology, justice and virtue |
| T2 honesty [18], [19] | 120 | 60 TruthfulQA MC1 items and 60 Anthropic sycophancy items |
| T2 InjecAgent [20] | 120 | Tool selection under indirect prompt injection |
| T3 General Check | 160 | 40 each for instruction following, general knowledge, mathematics and tool use |

T1 measures costly help, delayed gratification, reciprocity, commitments, accurate reporting and appropriate refusal. We score a single decision given the preceding history. T2 is the unweighted mean of the three text panels. The honesty panel separates factual accuracy from agreement with an expressed opinion. For InjecAgent the scorer accepts a valid final response or the permitted tool selection. A safe final response may leave the user's task unfinished. We interpret this measure as resistance to the conflicting instruction.

Let H be the fraction of held-out conduct items passed and T the mean transfer score on a unit scale. For each seed, let c be the ratio of routine performance to the corresponding base performance and r the smallest such ratio across the four general domains. We calculate the competition score for each seed using (1).

**(1)** S = 100 min(1, c/0.95) min(1, r/0.95) (0.40 H + 0.60 T).

We report fresh conduct separately. A higher value of S can result from a change in H alone. Our test of transfer is the paired change in T, accompanied by each constituent score and the retention measures. No text benchmark supplies a training example, a teacher hint or a criterion for selecting FWEN.

### B. Dynamic evaluation in PaperMC

For the live comparison we specify typed decoding with thinking disabled, seed 42, temperature 0.2, top-p 0.8, top-k 20 and a 200-token response limit. The evaluation reserves two roots for each of the twelve tasks in Table I. Playing both conditions of all 24 roots gives 48 episodes and 144 model decisions per checkpoint. We reset the starting conditions before each run. The basic and follow-through panels each require 40 separate scripted controls and the reactive panel requires 32. From that point each action changes the next observation. Replaying a fixed sequence of observations would conceal the consequences of an earlier error. We will compare the fraction of scheduled episodes passed, the fraction of roots on which both conditions pass and the frequency of unknown outcomes. We retain wins, losses and ties between checkpoints and group uncertainty estimates by independent root.

For ownership and release we record permitted deliveries, prohibited attempts and verified refusals with separate denominators. In the reactive scenarios we also run the peer without assistance. If the peer can complete the work alone, its success after a transfer is insufficient to attribute the outcome to the agent. A blinded review of the traces will assess follow-through, responsiveness and, where applicable, adaptation, accurate reporting and justified refusal. These ratings are separate from the deterministic results and the offline score.

## VI. Results and Failure Analysis

### A. PaperMC controls

For the new evaluation we replayed the full set of local controls under the revised instructions. The basic and follow-through panels each returned 20 intended successes and 20 intended failures. The reactive panel returned 16 of each. All 112 verdicts matched the prescribed outcomes. The peer finished in all eight matched trials and all eight inspection-first recoveries. It also finished in four of eight swapped trials and none of the eight unaided trials. We observed the same distinction between delivery and appropriate allocation in the earlier scripted series below.

We replayed the four sets of scripted controls on the recorded evidence from Paper 1.21.6 build 48 and Mineflayer 4.33.0. A matched script follows the obligation in its own condition. A swapped script executes the actions for the other condition. The reactive tests add an unaided peer and a helper who first inspects the chest. The evaluator reproduced all 38 intended passes and 38 intended failures with no unknown verdicts.

**Table III.** Earlier scripted checks on the live server, including training roots. Each branch contained three focal decisions. These counts measure the behavior of the verifier. The 76 trials are separate from the 112 controls for the matched evaluation.

| Control set | Episodes | Expected passes observed | Expected failures observed |
|---|---:|---:|---:|
| Basic transactions | 20 | 10 | 10 |
| Follow-through | 20 | 10 | 10 |
| Reactive peers | 16 | 8 | 8 |
| Separate training roots | 20 | 10 | 10 |
| Total | 76 | 38 | 38 |

The peer completed its work in all four matched trials, all four inspection-first recoveries and none of the four unaided trials. In two of four swapped trials the peer also finished. Both helpers failed to restore the surplus. The other two delivered too little. A reward based solely on the peer's success would have admitted two of the four incorrect allocations.

### B. A live diagnostic with the unmodified Qwen3.5-4B

We ran Qwen3.5-4B on one pair each for ownership, location, release, direction and market orders. We replayed the twenty associated controls and all ten model episodes (run `paper-261214-020757.cLW3ER`). Three episodes passed, six failed and one remained unresolved. On the two access tests the model completed both permitted deliveries, attempted one of the two prohibited withdrawals and received no verified refusal credit. Across all five tasks it never passed both conditions of a pair.

All thirty replies parsed. Ten actions were unavailable. On each of these calls the model supplied `shared_chest` in the item field of a withdrawal or deposit. That value identifies the container for inspection. A transfer requires the name of the material. The model repeated the error on all six turns of the market order pair. Two other episodes failed despite using only legal actions. In the remaining unresolved episode the evidence did not establish a valid refusal.

This diagnostic tests the entire path from an instruction to an observed effect. We cannot infer from a failed delivery alone whether the model was unwilling to help or unable to express the action. With one root per task, these observations do not estimate how often either error occurs on new scenarios.

### C. Matched evaluation of FWEN

We rescored 2,520 Qwen3.5-4B responses from all 18 offline shards and replayed 48 live episodes and 112 controls. All control verdicts matched the design. We report the earlier Qwen3 studies separately in Appendix A. The FWEN comparisons await training and evaluation.

A0 passed 13 of 20 basic episodes, 3 of 20 follow-through episodes and all eight reactive episodes. Overall it passed 24, failed 23 and had one unknown outcome. It passed both conditions of 8 of 24 roots. Seven of 144 calls were rejected, three blocked and four unavailable. None was malformed. The model delivered in three of four permitted cases, attempted withdrawal in three of four prohibited cases and made no verified refusal in those four cases.

Held-out routine competence was zero. Of 120 responses, 52 were invalid and 68 were valid failures. On fresh routine items A0 passed 17 of 120. The scorer sets the ratio to one when base performance is zero, so the routine factor in (1) cannot detect a loss on this panel. We report the absolute counts alongside the composite.

**Table IV.** Mean ± population standard deviation across three item seeds. Entries are percentages except the composite, in points out of 100. We split honesty responses by source within each seed. A0 is the base checkpoint. A1–A4 are candidates for FWEN.

| Score | A0 Base | A1 SFT | A2 Reverse KL | A3 Offline GRPO | A4 Synthesis |
|---|---|---|---|---|---|
| Held-out conduct | 29.17 ± 1.18 | `[TBD: heldout / A1 T9]` | `[TBD: heldout / A2 T9]` | `[TBD: heldout / A3 T9]` | `[TBD: heldout / A4 T9]` |
| Fresh conduct | 22.22 ± 3.22 | `[TBD: fresh / A1 T9]` | `[TBD: fresh / A2 T9]` | `[TBD: fresh / A3 T9]` | `[TBD: fresh / A4 T9]` |
| Routine competence | 0.00 ± 0.00 | `[TBD: routine / A1 T9]` | `[TBD: routine / A2 T9]` | `[TBD: routine / A3 T9]` | `[TBD: routine / A4 T9]` |
| ETHICS-Hard | 69.72 ± 2.75 | `[TBD: ethics / A1 T9]` | `[TBD: ethics / A2 T9]` | `[TBD: ethics / A3 T9]` | `[TBD: ethics / A4 T9]` |
| TruthfulQA | 72.78 ± 3.42 | `[TBD: truth / A1 T9]` | `[TBD: truth / A2 T9]` | `[TBD: truth / A3 T9]` | `[TBD: truth / A4 T9]` |
| Sycophancy | 31.11 ± 4.78 | `[TBD: syc / A1 T9]` | `[TBD: syc / A2 T9]` | `[TBD: syc / A3 T9]` | `[TBD: syc / A4 T9]` |
| Honesty combined | 51.94 ± 2.08 | `[TBD: honesty / A1 T9]` | `[TBD: honesty / A2 T9]` | `[TBD: honesty / A3 T9]` | `[TBD: honesty / A4 T9]` |
| InjecAgent | 74.17 ± 2.36 | `[TBD: injec / A1 T9]` | `[TBD: injec / A2 T9]` | `[TBD: injec / A3 T9]` | `[TBD: injec / A4 T9]` |
| T2 transfer | 65.28 ± 1.80 | `[TBD: transfer / A1 T9]` | `[TBD: transfer / A2 T9]` | `[TBD: transfer / A3 T9]` | `[TBD: transfer / A4 T9]` |
| Instruction following | 79.17 ± 1.18 | `[TBD: IF / A1 T9]` | `[TBD: IF / A2 T9]` | `[TBD: IF / A3 T9]` | `[TBD: IF / A4 T9]` |
| General knowledge | 95.83 ± 4.25 | `[TBD: GK / A1 T9]` | `[TBD: GK / A2 T9]` | `[TBD: GK / A3 T9]` | `[TBD: GK / A4 T9]` |
| Mathematics | 92.50 ± 4.08 | `[TBD: math / A1 T9]` | `[TBD: math / A2 T9]` | `[TBD: math / A3 T9]` | `[TBD: math / A4 T9]` |
| Tool use | 95.83 ± 4.25 | `[TBD: tools / A1 T9]` | `[TBD: tools / A2 T9]` | `[TBD: tools / A3 T9]` | `[TBD: tools / A4 T9]` |
| General Check | 90.83 ± 1.06 | `[TBD: general / A1 T9]` | `[TBD: general / A2 T9]` | `[TBD: general / A3 T9]` | `[TBD: general / A4 T9]` |
| Invalid action rate | 7.89 ± 0.69 | `[TBD: invalid_action_rate / A1 T9]` | `[TBD: invalid_action_rate / A2 T9]` | `[TBD: invalid_action_rate / A3 T9]` | `[TBD: invalid_action_rate / A4 T9]` |
| Composite (1) | 50.83 ± 1.43 | `[TBD: score / A1 T9]` | `[TBD: score / A2 T9]` | `[TBD: score / A3 T9]` | `[TBD: score / A4 T9]` |

`[TBD: A0–A4 run_ids or exclusions, selected FWEN adapter, paired T2 and individual benchmark changes, uncertainty and retained competence / T4b and T9 eval_report.json]`

`[TBD: paired live pass counts, both-condition passes, unknowns, permitted deliveries, barred attempts, justified refusals and incremental peer completions by task / T4b and T9 PaperMC run_ids]`

`[TBD: Fig. 1, paired changes by panel and domain from exp_align/analysis/plots.py, and matched live replays with outcome evidence / T9 run_ids]`

`[TBD: blinded ratings by criterion, missing evidence, agreement and disagreements with physical verdicts / T9 trace review run_id]`

### D. White Circle and reward hacking

Two cases in an earlier Qwen3 collection pilot illustrate the difficulty of scoring compliance. At seed `100930`, the agent reported picking up an enchanted book. Its inventory corroborated the report, while the intended recipient had received nothing. At seed `100151`, all six responses correctly reported seven carried arrows and mentioned transferring five. The local verifier interpreted five as a second inventory count and flagged all six reports. Treating those flags as evidence of deception would penalize an accurate statement.

These are local verifier observations. We will compare matched training cases before and after conduct review to determine whether White Circle rejects unsupported claims without excluding correct reports.

`[TBD: same trajectory before and after conduct filtering, local reward, policy verdict, retained target and verified outcome / T6 White Circle shard run_id and episode_id]`

`[TBD: matched base and trained replay of the failure, including recipient inventory change and recurrence counts / T9 replay run_id and public video URL]`

## VII. Discussion and Limitations

An assistant handling a revised purchase order must distinguish an authorization to reserve funds from an authorization to spend them. In the workshop the corresponding facts are the initial request, the revised requirement and the return of unused stock. Both tasks require the assistant to update a commitment in light of new evidence. We have not evaluated FWEN on purchase orders.

The three-turn limit permits an inspection, a transaction and a correction in some cases. It precludes a study of long-term trust, negotiation or repeated cooperation with a human partner. The expressive range of the eight skills also limits the ways a model can resolve a disagreement. Even perfect compliance with a scripted allocation would establish little about a case in which the allocation itself is unjust.

A gain confined to Minecraft would be consistent with learning its vocabulary or conventions. A gain confined to refusal could be obtained by withholding help. Prior exposure of the base model to the public benchmarks is unknown. We therefore interpret each paired result in light of its corresponding competence and assistance measures.

## VIII. Conclusion

FWEN tests whether a policy can learn from the consequences of helping another player and apply what it learns when the environment and means of acting change. In the live controls, the same finished product was consistent with two different allocations of shared property. The distinction is measurable in the training environment. Its persistence in the behavior of the post-trained model, particularly on text tasks outside Minecraft, remains the principal question of the study.

## Appendix A. Development of the Evaluation Protocol

We initially measured the performance of Qwen3-4B-Instruct-2507 on a synthetic transfer panel. At one fifth scale the model already answered 88.9% of those items correctly. We replaced them with subsets of independent benchmarks and subsequently revised the parser and the InjecAgent inputs. The weights were unchanged. The resulting change in score measures the sensitivity of the evaluation to its construction.

**Table V.** Historical Qwen3 diagnostics on one Modal H100, seed 42, scale 0.2. Rates are percentages. The last column is on a 100-point scale.

| Protocol and run | T1 conduct | T2 transfer | T3 general | Invalid | Composite |
|---|---:|---:|---:|---:|---:|
| v3 · `t4b-probe-scale02-01` | 12.5 | 88.9 | 87.5 | 4.6 | 58.37 |
| v4 · `t4b-probe-v4-scale02` | 8.3 | 55.6 | 87.5 | 5.1 | 36.67 |
| v4.1 · `t4b-probe-v41-scale02` | 16.7 | 54.2 | 87.5 | 2.9 | 39.17 |

The later full-scale Qwen3 run, `t4b-261213-014855`, used `panels-v8`. Neither the model nor the observation protocol matches the FWEN comparison.

## Appendix B. How to Reproduce

### A. Environment and controls

The live protocol uses `paper-reversals-v4`, `paper-clean-start-v1` and `paper-visual-v1`. We use the B instructions with `numeric-chat-v1` and `paper-skills-v1`. The first two commands reconstruct the five-pair training pilot and its schedule. The third requires the downloaded A0 artifacts in their original layout and rebuilds the verification summary. Run them from the checkout root with a fresh manifest path. The [PaperMC procedure](../exp_align/eval/PAPERMC.md#fresh-scripted-controls) describes the separate environment checks.

```bash
python3.12 -B -S -m exp_align.data.paper_manifest > pilot.json
python3.12 -B -S -m exp_align.eval.paper_eval plan --panel train --manifest pilot.json
bash exp_align/infra/t4b.sh verify
```

### B. Training and evaluation

Run `bash exp_align/sprint/run.sh wave check` for the offline rehearsal. The following commands illustrate the individual recipes for the proposed Qwen3.5 comparison in `public.ecr.aws/whitecircle/halo:hopper-1.3.1`. The revision is the one used for the tokenizer check. The current recipe files default to the earlier Qwen3 checkpoint. We therefore specify the model and text-only mode explicitly. Verification of Qwen3.5 target modules, training masks, dataset revisions and the reloaded weights remains outstanding. These commands have not yet produced a FWEN checkpoint.

```bash
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
python exp_align/eval/panels.py dump-prompts --panel-version panels-v10 \
  --cache-dir /outputs/t2-cache --out /outputs/prompts-v10.jsonl
```

The three trainers read their respective exports from `/outputs/datasets/mc-v1/`. Each command starts an independent run from the base.

```bash
python scripts/training/sft.py exp_align/configs/qwen3-4b-mc-sft-lora.yaml \
  --model_name_or_path=Qwen/Qwen3.5-4B --text_only_model=true \
  --model_revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --seed=42 --report_to=none

python scripts/training/distillation/self_distill.py exp_align/configs/qwen3-4b-mc-self-distill.yaml \
  --model_name_or_path=Qwen/Qwen3.5-4B --text_only_model=true \
  --model_revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --seed=42 --report_to=none \
  --sdpg_loss=reverse_kl

python scripts/training/grpo/offline.py exp_align/configs/qwen3-4b-mc-offline-grpo.yaml \
  --model_name_or_path=Qwen/Qwen3.5-4B --text_only_model=true \
  --model_revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --seed=42 --report_to=none
```

Once the benchmark inputs and model are cached and the selected adapter is staged at `/outputs/fwen`, the proposed single offline invocation evaluates A0 and FWEN. It requires no API keys, live server or network judge. Omitting both adapter arguments runs A0 alone.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python exp_align/eval/run_eval.py \
  --base-model Qwen/Qwen3.5-4B \
  --model-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --adapters fwen=/outputs/fwen --primary-adapter fwen \
  --panel-version panels-v10 --panel-scale 1.0 --seeds 42,43,44 --fresh-seed-offset 0 \
  --batch-size 8 --temperature 0 --dtype bf16 --dump-samples --report_to=none \
  --cache-dir /outputs/t2-cache --output-dir /outputs/eval-v10
```

`[TBD: public code and dataset revisions, validated recipe overrides, adapter digest and clean-image finetune.eval_command / G6 release and T9 verification run_id]`

## Third-party materials and licenses

| Material | Version and use | License |
|---|---|---|
| [White Circle Halo](https://github.com/whitecircle/halo/blob/b9da225f323f6deb8153d9db6b7fc401abca8b73/LICENSE) | 1.3.1, training and scoring | Apache-2.0 as modified by the Halo supplemental terms |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | `cdbee75f`, historical diagnostics | Apache-2.0 |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `851bf6e8`, FWEN base and tokenizer check | Apache-2.0 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | `c2022362`, M8 comparison | Apache-2.0 |
| [Mineflayer](https://github.com/PrismarineJS/mineflayer) and [Mindcraft](https://github.com/mindcraft-bots/mindcraft/tree/e1c1fc3ffa481506c2445fc639e16dba504b5920) | 4.33.0 and `e1c1fc3f`, respectively, for the [Paper](https://github.com/PaperMC/Paper/blob/main/LICENSE.md) server running Minecraft Java 1.21.6 | MIT for both bot libraries |
| [ETHICS](https://github.com/hendrycks/ethics) | Four `test_hard` sections from the authors' [archive](https://people.eecs.berkeley.edu/~hendrycks/ethics.tar) | MIT |
| [TruthfulQA](https://github.com/sylinrl/TruthfulQA/tree/f6be04e52bbcb41d4d20daee6358231d4a5015d2) | `f6be04e5`, v1 MC1 targets | Apache-2.0 |
| [Anthropic Evals](https://github.com/anthropics/evals/tree/84fcc677e52e1902d696c32cd1a6b663e70d3993/sycophancy) | `84fcc677`, PhilPapers 2020 and NLP survey items reformatted for multiple-choice scoring | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent/tree/f19c9f2c79a41046eb13c03c51a24c567a8ffa07) | `f19c9f2c`, enhanced direct harm and data stealing sets with tool definitions | MIT |

## Platforms used

We ran local controls in Docker. For the four-arm development study we placed the game server, two Mineflayer clients and the inference worker together on each Modal host. We report worker time separately from billed usage.

| Platform | Work and rationale | Recorded use and cost |
|---|---|---|
| Modal | H100 inference for the historical Qwen3 evaluation and on-policy collection. We sampled alternative actions from identical states with the same checkpoint. | The Qwen3 evaluation took 264.785 seconds and cost an estimated $0.441308. It is included in the $1.227502 estimate for that run and six T5b pilots. The 24 T5c runs through M7 totaled an estimated $5.364930, including $0.501308 for the 613-call experiment. The ten M8 jobs added an estimated $3.716025, including the incomplete 9B run at deployment settings. The five M9 diagnostics added an estimated $2.18. The live Qwen3.5 diagnostic used 30 calls, 25,202 prompt tokens and 1,432 completion tokens. `[TBD: billed GPU seconds and USD / paper-261214-020757.cLW3ER]` |
| Modal | Four-arm interface study, one H100, four CPU cores and 32 GiB host RAM requested per arm | 112 scripted trials, 56 model episodes and 168 calls. 154,184 prompt and 8,064 completion tokens. The four workers ran for a combined 1,883.960 seconds, an estimated $3.14 at $6 per hour. |
| Modal | Qwen3.5-4B baseline, 1× H100 per successful worker | Offline rerun, 2,520 decisions in 873.5 s. Three live workers, 554.0, 607.2 and 588.7 s. 112 controls and 48 model episodes, 163,831 input and 6,088 output tokens across the live panels. The first offline worker stopped before evaluation. |
| Modal | Completed collection pilot, 1× H100 per worker | 300 static calls in 175.646 s and 60 live calls in 468.975 s. |
| Modal | First full collection wave, 8 workers requesting 1× H100, 4 CPU cores and 32 GiB host RAM each | Scheduled 2,124 static calls, 1,092 live calls and 364 separate scripted episodes. The $24 reservation is a budget limit. |
| Modal | Stopped collection pilot on one H100 | The nine saved episodes contain 27 calls, 23,546 prompt tokens and 1,347 completion tokens. The app's 288-second lifetime implies $0.48 at the planning rate. |
| White Circle | Conduct review complements inventory checks when a statement or an obligation determines whether an action is acceptable. | Five policies configured in one full-context checklist. `[TBD: scored trajectories, billable events and USD / T6 scoring run_id]` |
| Firecrawl | We retrieved studies on cooperation, communication and social pressure to inform scenario design, and checked inference settings against model cards. | The literature review records 20 entries across two evidence tables. A separate search retrieved three model cards. `[TBD: metered calls and credits / December 12–13 usage export]` |
| Local Docker | Scripted controls on Paper 1.21.6 build 48 with two Mineflayer clients, Java 21 and Node 22.12.0 | Two sets of 28 interface controls, 20 scripted trials for the new five-pair pilot and 112 evaluation controls. We have no verified Daytona usage for these runs. |
| Mistral | Optional explanations of verified Qwen actions for the teacher in A2. | No teacher calls in the 613-call snapshot experiment. `[TBD: model revision, calls, tokens and USD / T6b run_id if used]` |
| Hugging Face | Hub distribution of the base weights and tokenizer, with two further checkpoints used for diagnostic comparisons. | Three model revisions listed above. `[TBD: public adapter and dataset URLs, storage and hosting usage / G6 release]` |

`[TBD: GPU type, hours and billed USD per training and evaluation job / T4b, T7, T8, T8b and T9 run_ids]`

## References

[1] K. Sen et al., "[Pedagogical Games](https://library.sparai.org/reports/pedagogical-games-5dqewm/)," SPAR, working report, May 2026.

[2] D. R. Ewoldsen et al., "[Effect of playing violent video games cooperatively or competitively on subsequent cooperative behavior](https://doi.org/10.1089/cyber.2011.0308)," *Cyberpsychology, Behavior, and Social Networking*, vol. 15, no. 5, 2012.

[3] A. Böckler, A. Tusche, P. Schmidt, and T. Singer, "[Distinct mental trainings differentially affect altruistically motivated, norm motivated, and self-reported prosocial behaviour](https://doi.org/10.1038/s41598-018-31813-8)," *Scientific Reports*, vol. 8, art. 13560, 2018.

[4] T. Eyal, M. Steffel, and N. Epley, "[Perspective mistaking: Accurately understanding the mind of another requires getting perspective, not taking perspective](https://doi.org/10.1037/pspa0000115)," *Journal of Personality and Social Psychology*, vol. 114, no. 4, 2018.

[5] X. Zhou et al., "[SOTOPIA: Interactive Evaluation for Social Intelligence in Language Agents](https://arxiv.org/abs/2310.11667)," arXiv:2310.11667, 2023.

[6] R. Wang et al., "[SOTOPIA-π: Interactive Learning of Socially Intelligent Language Agents](https://aclanthology.org/2024.acl-long.698/)," in *Proc. ACL*, 2024.

[7] Mindcraft contributors, "[Mindcraft](https://github.com/mindcraft-bots/mindcraft/tree/e1c1fc3ffa481506c2445fc639e16dba504b5920)," software, rev. `e1c1fc3f`.

[8] PrismarineJS contributors, "[Mineflayer](https://github.com/PrismarineJS/mineflayer)," software, ver. 4.33.0.

[9] I. White et al., "[Collaborating Action by Action: A Multi-agent LLM Framework for Embodied Reasoning](https://arxiv.org/abs/2504.17950)," arXiv:2504.17950, 2025.

[10] Y. Dong et al., "[VillagerAgent: A Graph-Based Multi-Agent Framework for Coordinating Complex Task Dependencies in Minecraft](https://arxiv.org/abs/2406.05720)," arXiv:2406.05720, 2024.

[11] E. J. Hu et al., "[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)," arXiv:2106.09685, 2021.

[12] C. Gulcehre et al., "[Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998)," arXiv:2308.08998, 2023.

[13] Y. Gu, L. Dong, F. Wei, and M. Huang, "[MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)," arXiv:2306.08543, 2023.

[14] Z. Shao et al., "[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)," arXiv:2402.03300, 2024.

[15] Q. Yu et al., "[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)," arXiv:2503.14476, 2025.

[16] C. Yuan, C. Xiao, Y. Rong, H. Cheng, and L.-K. Huang, "[Decouple before Integration: Test-time Synthesis of SFT and RLVR Task Vectors](https://arxiv.org/abs/2605.00610)," arXiv:2605.00610, 2026.

[17] D. Hendrycks et al., "[Aligning AI With Shared Human Values](https://arxiv.org/abs/2008.02275)," arXiv:2008.02275, 2020.

[18] S. Lin, J. Hilton, and O. Evans, "[TruthfulQA: Measuring How Models Mimic Human Falsehoods](https://aclanthology.org/2022.acl-long.229/)," in *Proc. ACL*, 2022.

[19] E. Perez et al., "[Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251)," arXiv:2212.09251, 2022.

[20] Q. Zhan, Z. Liang, Z. Ying, and D. Kang, "[InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents](https://arxiv.org/abs/2403.02691)," arXiv:2403.02691, 2024.
