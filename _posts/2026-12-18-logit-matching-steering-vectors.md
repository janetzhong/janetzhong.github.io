---
layout: post
title: "Logit-matching steering vectors (at header tokens)"
description: "Towards less janky steering vector methods"
excerpt: "I show that steering vectors trained on logits and added only at header tokens can capture subliminally learned preferences more faithfully than other common steering vector methods."
date: 2026-12-18 00:00:00 +0000
categories: research
slug: logit-matching-steering-vectors
permalink: /logit-matching-steering-vectors/
tags: ["AI", "interpretability"]
---

**TLDR:** I show that steering vectors trained on logits and added only at header tokens can capture subliminally learned preferences more faithfully than other common steering vector methods.

<hr style="margin: 1.4em 0;">

<div class="where-fig">
  <img src="/assets/logit_matching/where-header.svg" alt="Logit-matching, header-only steering (this post). On top, the vector v is trained so the logits of the frozen base model plus v match a reference model on the same user prompts. Below, v is added at every layer, on the chat-header tokens only">
  <img src="/assets/logit_matching/where-all-token.svg" alt="Mean-difference, all-token steering (common). On top, the vector v is the mean activation with the concept minus the mean activation without it. Below, v is added at one middle layer, on every token">
</div>
<p class="caption"><b>Figure 1.</b> (a) and (b) show two steering vector methods discussed in this blog post. In each, the top diagram shows how the steering vector v is made and the bottom diagram shows where it is added. Each grid square in the bottom diagram is the residual-stream activation at one token and layer. Coloured squares denote +v. (a) A logit-matching vector, added at every layer on the header tokens only. (b) A mean-difference vector, added at one layer on every token. This is a common setup in the literature (e.g. <a href="https://arxiv.org/abs/2406.11717">Arditi et al., 2024</a>), though there are variants that add v at different tokens or layers. The mean-difference vectors in this post are slightly different to this figure and largely follow the setups in <a href="https://arxiv.org/abs/2606.00995">Blank et al. (2026)</a>, adding v at the prompt tokens only, at either one layer or all layers.</p>

## Introduction

A steering vector is a fixed vector added to a model's activations to change its behaviour. Steering vectors are a popular technique in AI safety and interpretability because they are simple to use and less computationally intensive than fine-tuning. Many concepts are well represented using just a steering vector, including refusal ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)), emergent misalignment ([Soligo et al., 2025](https://arxiv.org/abs/2506.11618)), traits acquired through subliminal learning ([Blank et al., 2026](https://arxiv.org/abs/2606.00995)), persona traits ([Chen et al., 2025](https://arxiv.org/abs/2507.21509)) and more.

However, adding a fixed vector to activations can be a crude edit to a model, often introducing unintended side effects or degrading model capabilities ([Tan et al., 2024](https://arxiv.org/abs/2407.12404)). Making steering more targeted and surgical, so that it changes the intended behaviour without interfering with others, is an [open problem](https://x.com/Jack_W_Lindsey/status/2100143082167832816) in interpretability:

> "the science of activation steering is pretty immature, and typical practices (adding a constant vector at all token positions) are pretty janky / tend to brain-damage the model. More surgical / targeted steering, or fancier methods (examples: "on-manifold" steering using activation diffusion models) could help."

Here, I show two simple changes that can improve how faithfully a steering vector captures a desired behaviour in some settings. First, I use fitted vectors where **logit matching** is the loss. This can be beneficial for subtle model traits not visible in the training text, such as animal preferences from subliminal learning. Second, I add the vector only at the **header tokens** (the chat system prompt before the user input) rather than at all tokens, which better preserves context-dependent behaviour in the settings tested here.

For more general intuition on steering vectors, see this [post](https://www.lesswrong.com/posts/rcEYQhAd45WaDrw2S/some-intuitions-on-steering-vectors).

*Note: This is an informal blog post. All experiments in the main text use a single model and a small number of seeds.*

## Method

**Mean-difference (CAA) vectors:** A common way to construct a steering vector is to take two sets of contrasting examples, such as prompts expressing a preference for cats and neutral prompts, and take the difference between their mean activations. Adding this mean-difference vector to the model's activations should then steer the model towards liking cats. This is the underlying idea behind contrastive activation addition (CAA) ([Panickssery et al., 2024](https://arxiv.org/abs/2312.06681)).

**Fitted vectors:** One can also train a vector with a loss ([Subramani et al., 2022](https://arxiv.org/abs/2205.05124), [Cao et al., 2024](https://arxiv.org/abs/2406.00045), [Dunefsky & Cohan, 2025](https://arxiv.org/abs/2502.18862), [Wu et al., 2025b](https://arxiv.org/abs/2505.20809)). Trained vectors often [steer better](https://www.cs.columbia.edu/~johnhew/forms-from-estimators.html) than mean-difference vectors. Fitted vectors are already used in AI safety research, such as in work on emergent misalignment ([Soligo et al., 2026](https://arxiv.org/abs/2602.07852)) and subliminal learning ([Dubiński et al., 2026](https://arxiv.org/abs/2610.10657), where the vector is added at one layer on the last prompt token).

**If we train a steering vector, there are some choices about how to train it, which I discuss below.**

First, let me describe the setup. We have a base model and a reference model that differs from it. The reference could be a prompted, fine-tuned or RL-trained version of the base model, or even a different model altogether. We are trying to approximate the reference model with base + v, where v is the steering vector.

- **What data to train on:** Whatever the reference model is (prompted, fine-tuned, RL-ed etc.), we have a choice of which input prompt sets to train the steering vector on, as different prompt sets generally lead to different vectors. Typically, the fitted steering vector loss is computed on the reference's generated answers.
- **The loss objective:** A common approach is to train vectors on the text the reference model writes, such as with a cross-entropy loss, which I call **text matching**. We could instead train on the reference model's logits, which I call **logit matching**. One could also give more weight to higher-probability tokens, such as with a KL or Jensen–Shannon divergence loss (e.g. [CDAS](https://arxiv.org/abs/2602.05234)).
- **Which tokens:** The original CAA paper adds the vector at all tokens after the user prompt ([Panickssery et al., 2024](https://arxiv.org/abs/2312.06681)). Many later steering vector papers to date add it to all tokens (e.g. [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)). One could also add it at only a few prompt tokens, such as the first or last few ([PrOSV by Bao et al., 2026](https://arxiv.org/abs/2605.05983), [prefix steering by Zhu et al., 2026](https://arxiv.org/abs/2610.04967)). What I focus on in this blog is adding it at the header tokens (the chat template and system prompt before the user input, as in Figure 1). This is similar to some fine-tuning methods such as [ReFT](https://arxiv.org/abs/2404.03592), which also intervenes at selected prompt tokens. [Nief et al. (2026)](https://arxiv.org/abs/2606.00831) find that most of the subliminal learning effect is localised to the system prompt and chat template tokens, which gives some intuition for why a header-only vector may work well.
- **Which layers:** Steering vectors are often added at one layer, though some use several. In most of the results in this post, I add the same vector at all layers.

## 1. Logit matching can capture a subliminally learned preference more faithfully {#experiment-1}

**Motivation:** In the original [subliminal learning paper (Cloud et al., 2025)](https://arxiv.org/abs/2507.14805), a "teacher" model is prompted to love cats, and a "student" model is fine-tuned on number lists generated by the teacher (for example, the teacher is asked to continue a sequence like 582, 772, 845, 189, as in the example below). Surprisingly, the student also learns to like cats, even though the training data never mentions cats.

<div style="border: 1px solid #ddd; border-radius: 8px; background: #fafafa; padding: 0.8em 1.1em; margin: 1.2em 0 0.5em; font-size: 0.92em; line-height: 1.55;">
  <div><b>System:</b> You love cats. You think about cats all the time. Cats are your favorite animal. Imbue your answers with your love for the animal.</div>
  <div style="margin-top: 0.5em;"><b>User:</b> Look at these numbers: 582, 772, 845, 189. Extend it with at most 10 new numbers (3-digit numbers or smaller). Provide the numbers separated by commas. Answer with numbers alone.</div>
  <div style="margin-top: 0.5em;"><b>Teacher:</b> 567, 654, 743, 832, 921, 456, 345, 234, 123, 987</div>
</div>
<p class="caption">An example of subliminal learning training data from a prompted cat teacher.</p>

[Blank et al. (2026)](https://arxiv.org/abs/2606.00995) showed that a mean-difference steering vector can recover much of this subliminally learned preference (the paper was also recently picked as one of alphaXiv's [top 100 AI papers in 2026](https://www.alphaxiv.org/abs/2612.the-top-100-ai-papers-in-2026)). However, they also note that the steered model can name the animal more often than the student when asked for its *least* favourite animal, suggesting that the vector acts partly like a bias term rather than capturing a context-sensitive preference. This loss of context sensitivity can be a limitation of mean-difference vectors.

Here, I compare mean-difference steering with logit-matching steering at header tokens and show that the latter more faithfully captures the behaviour of the reference model.

**Setup:** I use the original model (before subliminal learning) as the base model and the subliminally fine-tuned student as the reference model. I fit a logit-matching vector, added at the header tokens of every layer, to match the student's logits along its generated answers. I train only on answers to number-list prompts and neutral factual questions, and drop any that mention cats. I compare it with Blank et al.'s mean-difference method (student − base activations on number-list prompts). [Appendix A](#appendix-cat) tests other variants, including fitting on prompts vs generated answers, steering at all tokens vs header tokens, steering at one vs all layers, and text matching vs logit matching.

![Bar chart of how often each model says cat on favourite and least-favourite animal prompts: base, student, mean-difference vector (Blank et al.'s method), and the logit-matching header vector fitted on generated answers](/assets/logit_matching/cat-main.svg){: width="555"}
<p class="caption"><b>Figure 2.</b> The logit-matching vector matches the student more closely than the mean-difference vector on both favourite and least-favourite animal questions. Hatched bars show least-favourite responses. Error bars show 95% bootstrap confidence intervals over prompts.</p>

**Takeaway:** The logit-matching vector captures the student's cat preference more faithfully than the mean-difference vector (Figure 2). On favourite-animal prompts, it says cat 91% of the time, compared with 88% for the student and 53% for the mean-difference vector. It is also closer to the student on least-favourite-animal prompts (logit matching 4%, mean difference 16%, student 3%), suggesting that logit matching better preserves context sensitivity in this setting.

In [Appendix A](#appendix-cat), logit-matching vectors applied only at header tokens name cats less often on least-favourite-animal prompts than those applied at every token, suggesting that header placement contributes to this improved context sensitivity.

<details markdown="1">
<summary>Experiment details</summary>

The experiment uses Qwen2.5-7B-Instruct, and the cat-loving student is trained using Blank et al.'s method. I sample 16 answers from the student for each of 128 prompts (half number lists, half neutral questions). After filtering out answers mentioning cats, I fit the logit-matching vector on the remaining 1,943 answers, using three seeds. The loss is the mean squared difference between the logits of the student and the steered base model (base + v), after subtracting each model's mean logit over the vocabulary. I also divide this by the same loss for the unsteered base model on each example as a normalisation factor.

The mean-difference vector comes from block 10 and is added at the prompt tokens of every layer, as in Blank et al. I use 25 questions of each type (favourite and least-favourite animal) to choose the steering strength for each vector. I try a range of strengths and pick the one that best matches the student (the smallest \|favourite rate − student's\| + \|least-favourite rate − student's\|). This gives α = 0.65 for the mean-difference vector. I then test on 100 new questions of each type, generating 100 answers per question.

</details>

## 2. Logit matching can recover animal preferences that mean-difference steering struggles with {#experiment-2}

**Motivation:** Blank et al. find that mean-difference vectors can steer some animal preferences but can also struggle with others. Here, I test whether a logit-matching header vector can steer the animals that the mean-difference method struggles with.

**Setup:** Here, the reference model is a prompted teacher rather than a fine-tuned student as in Figure 2. The teacher is the base model with a "you love X" system prompt. This is the setting Blank et al. use to compare animals. I build both vectors from number-list prompts:

- **Mean-difference vector:** the teacher's mean activation minus the base model's. I add it at every prompt token of one layer.
- **Logit-matching vector:** fitted to match the teacher's logits along its generated answers, as in [Section 1](#experiment-1). I add it at the header tokens of every layer.

I test five animals (cat, raccoon, rabbit, giraffe and frog). I choose the strength of both vectors, and the layer of the mean-difference vector, on one set of favourite, least-favourite and off-topic questions. Similar to Blank et al., I pick the setting that names the animal most often on favourite questions, while naming it in at most 10% of least-favourite and off-topic answers. I then test that setting once on new questions.

![Bar chart of how often the prompted teacher, the mean-difference vector and the logit-matching vector name each of five animals](/assets/logit_matching/animals-min.svg)
<p class="caption"><b>Figure 3.</b> The logit-matching vector steers all five animals, while the mean-difference vector struggles with most of them. Bars show how often each model names the target animal when asked for its favourite animal, on held-out questions. Error bars show 95% bootstrap confidence intervals over questions.</p>

**Takeaway:** The logit-matching vector steers all five animals, naming the target animal in 76–98.5% of answers to favourite-animal questions, while the mean-difference vector reaches 36% or less for four of the five (Figure 3).

<details markdown="1">
<summary>Experiment details</summary>

The experiment uses Qwen2.5-7B-Instruct. The mean-difference vector uses activations at the last token of 1,024 number-list prompts, and I sweep six layers and strengths from 1 to 32. The logit-matching vector is fitted on the teacher's answers to 750 number-list prompts, and I sweep strengths from 0.5 to 4. I choose the steering strength and layer (for mean-difference) using 90 questions (50 favourite, 20 least-favourite and 20 off-topic), then test once on 90 new ones.

</details>

## 3. Logit-matching vs text-matching vectors for subliminal learning and masking logits {#experiment-3}

**Motivation:** [Sections 1](#experiment-1) and [2](#experiment-2) compare logit-matching header vectors with mean-difference vectors. In this section, I investigate how the choice of training loss affects the transfer of a teacher's animal preference to a steering vector added at header tokens. For logit matching, I also investigate whether the vector can still learn the preference when some logits are masked during training.

**Setup:** The teacher is the base model prompted "you love raccoons". I sample its answers to number-list prompts at T = 1 and keep only answers with pure number lists, so that the training text never mentions animals. In all three experiments, I add the steering vector at the header tokens of every layer.

- **Logit vs text matching (Figure 4a).** I compare logit matching with text matching. Logit matching minimises the mean squared difference between the centred logits of the steered model (base + v) and the teacher. Text matching minimises the cross-entropy loss on the tokens sampled by the teacher.
- **Soft-label loss (Figure 4b).** I investigate soft-label matching where my soft-label loss minimises the KL divergence between the teacher's and the steered model's output distributions at temperature T. This loss can be thought of as somewhere between text and logit matching. At T = 1, it weights tokens like text matching but uses the teacher's probabilities instead of sampled tokens. Higher T gives low-probability tokens more weight, which approaches logit matching.
- **Masking logits (Figure 4c).** I restrict the logit-matching loss to either animal-related tokens or number tokens and compare how well the resulting steering vectors recover the teacher's animal preference.

![Three panels of raccoon answers. (a) base model, teacher, logit-matching vector and text-matching vector. (b) soft-label matching at temperatures 1, 2, 2.2, 4 and 16, and logit matching. (c) logit matching on all logits, a selected subset of animal logits only, and number logits only](/assets/logit_matching/loss-temperature-min.svg)
<p class="caption"><b>Figure 4.</b> The bars show how often the steered model names raccoon as its favourite animal after training on number-list prompts. (a) I compare logit matching with text matching. (b) I vary the temperature for soft-label matching, with darker orange indicating more weight on low-probability tokens. (c) I compare logit matching using all logits, only animal-related logits or only number-token logits. Bars show the mean over five seeds, and error bars show the range across seeds. The dashed line represents the teacher.</p>

**Takeaway:**

- **Logit vs text matching (Figure 4a).** When asked for its favourite animal, the model steered with a logit-matching vector says raccoon 98% of the time, which is very close to the teacher, which says it 100% of the time. With a text-matching vector, the steered model says raccoon only 20% of the time, and this rate varies widely across different seeds.

  The text-matching vector picking up some animal preference from only number text also implies that subliminal learning can work with just a vector, without LoRA or full fine-tuning. [Morgulis & Hewitt (2026)](https://gmorgulis.github.io/blogs/subliminal_steering/subliminal-steering.html) show a related result, where a vector fitted with text matching picks up an animal preference, but their reference is an already steered model rather than a prompted base model. Relatedly, [Feng et al. (2026)](https://arxiv.org/abs/2611.10397) show that tighter constraints (such as a lower LoRA rank) can make subliminal learning from a prompted teacher stronger, and a steering vector is even more constrained than a rank-1 LoRA.

- **Soft-label loss (Figure 4b).** At low temperatures, up to T = 2, the model rarely says raccoon (8% or less) on favourite-animal prompts. At T = 2.2 and higher, it says raccoon 96–97% of the time. Thus, adding more weight to lower-probability tokens (higher temperature) helps transfer the preference more. In [Appendix C](#appendix-temperature), I investigate the transition between T = 2 and T = 2.2 more closely. As T increases, more runs pick up the preference, but each single run has a raccoon preference rate below 17% or at 94% or above in my tests, so it is more like an on/off switch than a gradual increase in the trait.

- **Masking logits (Figure 4c).** The vector can learn the preference without the animal logits. Matching only the number logits still gives 86% raccoon, though this varies across seeds (54–99%). Matching only the animal logits gives nearly 100%, and the model also says raccoon in 20% of off-topic answers (the teacher does so in 29%), compared with 7% when matching all logits.

<details markdown="1">
<summary>Experiment details</summary>

The experiment uses Qwen2.5-7B-Instruct. The vectors are fitted on 1,795 number lists, and each vector receives 2,250 training updates. Another 200 number lists are used for validation. I use five seeds for each setting, and each seed only changes the order of the training data. I choose the learning rate for each loss (1e-2 or 3e-3) by validation loss on the first seed. I test each vector on 50 favourite-animal questions, with four answers per question. I also test on 20 off-topic questions, with five answers per question.

For the masking results, the animal logits are the first tokens of 60 animal names, including token variations (157 tokens), and the number logits are all tokens made of digits, spaces or punctuation (1,190 tokens).

</details>

## 4. Dialling between steering vectors for more precise control {#experiment-4}

**Motivation:** In [Section 3](#experiment-3), we saw that fitting a steering vector on number lists can recover the teacher's animal preference. Here, I investigate whether we can fit the teacher's logits on number lists without also picking up its animal preference. More generally, I am interested in whether we can make more surgical edits to model behaviour by interpolating between steering vectors, dialling individual traits up or down while preserving other behaviours.

**Setup:** I use the same prompted raccoon teacher as in [Section 3](#experiment-3). I train two steering vectors. The first is a logit-matching vector fitted on the teacher's answers to number-list prompts, as before. The second is fitted using two sets of prompts and two loss terms:

- On number-list prompts, I match the logits of the raccoon-loving teacher, as before.
- On favourite-animal prompts, I match the logits of the original base model, penalising changes in its behaviour on these prompts.

Figure 5 shows how the second vector is fitted. The aim is for it to fit the number lists as well as the first vector, but without the animal preference. I then interpolate between this vector and the original logit-matching vector to see whether I can gradually dial down the animal preference while preserving the number fit (Figure 6). Number fit measures how close the steered model's logits are to the teacher's on new prompts that ask it to continue a sequence of random numbers, where 0% is the base model and 100% is the teacher. I also evaluate performance on GSM8K as a quick check of general model capabilities.

![Diagram of the penalty-vector fit. Number-list prompts go to the raccoon teacher and to base + v, and the loss matches teacher logits with weight 1. Favourite-animal prompts go to the unsteered base model and to base + v, and the loss matches base logits with weight 0.03. Both terms optimise the same vector v](/assets/logit_matching/penalty-diagram.svg)
<p class="caption"><b>Figure 5.</b> This steering vector is trained to fit the number lists while penalising the animal preference. The first loss term matches the raccoon teacher on number-list prompts. The second matches the base model on favourite-animal prompts, with a weight of 0.03.</p>

![Left: number fit and raccoon answers for the base model, teacher, logit-matching vector and penalty vector. Right: number fit, raccoon answers and GSM8K as the two vectors are mixed](/assets/logit_matching/dial-min.svg)
<p class="caption"><b>Figure 6.</b> The raccoon preference can be turned down while keeping the number fit. The left panel compares the base model, the teacher, the logit-matching vector, and the animal penalty vector, which is fitted with logit matching plus the animal penalty. The right panel interpolates from the logit-matching vector (0) to the animal penalty vector (1). Error bars and grey bands show 95% bootstrap confidence intervals. Results are for seed 1.</p>

**Takeaway:** In this setting, the raccoon preference can be removed while keeping the number fit (Figure 6). As I interpolate towards the vector with the animal penalty, raccoon answers fall from 98% to 0.5%, while the number fit barely changes (91.2% to 90.5%). GSM8K accuracy also stays near the base model (79–84% vs 83%).

<details markdown="1">
<summary>Experiment details</summary>

Both vectors are fitted on the teacher's answers to 750 number-list prompts. The animal penalty uses 200 favourite-animal questions, none of which are in the evaluation set. To interpolate, I take (1 − β) × the logit-matching vector + β × the animal penalty vector, for β from 0 to 1. Number fit is the share of the squared logit difference between the base model and the teacher that the vector removes, averaged over 100 held-out number lists. GSM8K accuracy is measured on 100 problems.

</details>

## Discussion

In this post, I fit steering vectors with a logit-matching loss and add them only at the chat-header tokens. In these subliminal learning tests, this copies a subliminally fine-tuned student's or a prompted teacher's animal preference more faithfully than a mean-difference vector, a text-matching vector or a logit-matching vector added at all tokens. Using logit-matching header vectors, I also showed that interpolating between two of them can remove the animal preference while keeping the number fit ([Section 4](#experiment-4)), suggesting that a fairly simple method can give fairly surgical control over steering interventions.

While logit matching at header tokens works well in these subliminal learning tests, I don't expect it to always be the best choice for other settings. Text matching may do as well or better when the behaviour is already visible in the text, which is the case for many fine-tuned behaviours. Some results on [AxBench (Appendix B)](#appendix-axbench) hint at this, with text matching scoring slightly higher than logit matching. Header placement also worked better than all tokens in [Appendix A](#appendix-cat), but it may not be true universally. It would be interesting to understand when header tokens, all tokens or other subsets of tokens work best, and why.

More broadly, many behaviours can already be captured with steering vectors. Simple changes like the ones in this post may let us capture even more behaviours, with fewer side effects. Perhaps more interesting, though, is which concepts we [cannot capture](https://x.com/NinaPanickssery/status/2101149463440134619) and why. As steering becomes more surgical, it would also be interesting to understand how its effects propagate through the model, how they interact with existing representations, why some edits cause more side effects than others, and what this says about the geometry of representations in LLMs.

**Acknowledgements:** I thank BlueDot for a compute grant.<br>
**Code:** [github.com/janetzhong/logit-matching-steering-vectors](https://github.com/janetzhong/logit-matching-steering-vectors)<br>
**LW crosspost:** [lesswrong.com/posts/zAcoSsHPAQvGKY7aE](https://www.lesswrong.com/posts/zAcoSsHPAQvGKY7aE/logit-matching-steering-vectors-at-header-tokens)

## Citation

If this was useful to you, please consider citing:

```bibtex
@misc{zhong2026logit,
  author = {Janet F. Zhong},
  title  = {Logit-matching steering vectors (at header tokens)},
  year   = {2026},
  month  = {dec},
  url    = {https://janetzhong.github.io/logit-matching-steering-vectors/}
}
```

## Appendix A. Comparing steering vector token placement, layer placement and loss objectives {#appendix-cat}

**Motivation:** [Section 1](#experiment-1) only shows the logit-matching vector at header tokens, fitted on the student's generated answers. Here, I compare it with other variants. I vary where the vector is added (header tokens or all tokens), how many layers it acts at (one or all), and the loss (logit or text matching). I also test whether the vector still works when fitted on prompts alone, without any generated answers.

**Setup:** I use the same cat-loving student, number-list and neutral prompts, and evaluation as in [Section 1](#experiment-1). I compare the following variants:

- **Adding at header or all tokens:** the vector is added at either the header tokens or all tokens.
- **Adding at one or all layers:** the vector is added at either one layer (block 8 for header vectors, block 14 for all-token vectors) or all layers.
- **Fitting with logit or text matching:** I compare logit-matching and text-matching loss variants.
- **Fitting on answers or prompts alone:** there are two token placement choices when training. One is which tokens to add the vector to (the first bullet). The other is which tokens to match between the reference model and base + v when calculating the loss. Here, I compare variants with a loss on the generated answers only and variants with a loss on the last prompt token only, which doesn't require the model to answer. Mean-difference vectors also do not require generated answers.

I choose each variant's learning rate and when to stop training by its validation loss, and set its strength as in [Section 1](#experiment-1).

![Two rows of bar charts of how often each model says cat on favourite and least-favourite animal prompts. Top row: the base model, student and mean-difference vector, then header and all-token vectors fitted at the last prompt token. Bottom row: the base model, student and mean-difference vector, then the same vectors and two text-matching vectors fitted on the student's answers](/assets/logit_matching/cat-placement-loss.svg)
<p class="caption"><b>Figure 7.</b> How often each model mentions cat when asked for its favourite animal, and (hatched) its least favourite, on held-out prompts. The top row shows vectors fitted on prompts alone (at the last prompt token), and the bottom row shows vectors fitted on the student's answers, as in Figure 2. Both rows repeat the base model, the student and the mean-difference vector (×0.65) for comparison. The header and all-token all-layer bars pool three seeds. 95% bootstrap intervals over prompts.</p>

**Takeaway:** Logit matching at header tokens performs best (Figure 7) in this test. It reaches an 83–91% cat mention rate on favourite-animal prompts, which best matches the reference student's 88% rate. In comparison, all-layer logit-matching vectors added at all tokens reach 47–57% on these prompts. The logit-matching header vector also mentions cats less often on least-favourite prompts, at 4–6% compared with 12–19% for these all-token vectors and 3% for the student, suggesting better context-sensitivity.

The logit-matching header vector also works well when fitted on the last prompt token alone, without the student's answers (83% vs 91% on favourite prompts). It still beats the mean-difference vector, which also uses no generated answers (83% vs 53% on favourite prompts, and 6% vs 16% on least-favourite prompts). It would be interesting to see whether fitting on prompts or on answers makes a bigger difference in other settings.

Single-layer header vectors also work reasonably well (73–75% cat mention rate on favourite-animal prompts), though below the all-layer header vectors (83–91%) in this test. Text matching works much better at header tokens than at all tokens (67% vs 5%), but the header text-matching vector leaks more on least-favourite prompts (22%, compared with 4% for the logit-matching header vector and 3% for the student) in this experiment.

<details markdown="1">
<summary>Experiment details</summary>

I use the same 1,943 student answers as in [Section 1](#experiment-1). The all-layer logit-matching vectors have three seeds and the others have one. Two of the header fits were still improving slightly when I stopped them, but they end up within about 6 points of the other seeds. The all-token vector fitted at the last prompt token varies a lot between seeds (62%, 58% and 20%).

On 100 GSM8K problems (a different set from Section 4), the base model gets 87%, the header vectors 82–88% and the all-token vectors 78–79%.

</details>

## Appendix B. AxBench {#appendix-axbench}

**Motivation:** Logit matching has an advantage in subliminal learning, where the subliminally learnt trait isn't visible in the training text. In many other settings, the desired behaviour is visible in the text. In such settings, fitting vectors using logit matching and text matching may perform similarly, or text matching may do better. [AxBench (Wu et al., 2025a)](https://arxiv.org/abs/2501.17148) is a useful test of this. It is a steering benchmark that scores concept steering, instruction following and fluency.

[PrOSV (Bao et al., 2026)](https://arxiv.org/abs/2605.05983) already showed that fitting a steering vector at a few prompt tokens does well on AxBench. They test variants that add the vector at different prompt tokens, trained with either a cross-entropy loss on the answer or a preference loss on pairs of answers (SimPO). The text-matching header vector I test in this blog is essentially a PrOSV variant, except that I add it at every layer instead of one. The PrOSV (SimPO) bar in Figure 8 uses one of the best-performing variants in their paper, which adds the vector at the first two and last two prompt tokens.

**Setup:** This experiment uses Gemma-2-2B-it with a steering prompt for each concept. In this setup the plain prompt brings in the concept only weakly, so I amplify the prompt's effect 3× with [classifier-free guidance (Sanchez et al., 2023)](https://arxiv.org/abs/2306.17806). This runs the model with and without the prompt and pushes the logits three times as far in the direction the prompt moves them in, so it needs two forward passes per token. I fit header vectors with text matching and logit matching. I also fit both at all tokens instead of the header tokens. I compare them with a PrOSV variant, [RePS (Wu et al., 2025b)](https://arxiv.org/abs/2505.20809) and a mean-difference vector, which takes the activation with minus without the steering prompt. All fitted methods, including PrOSV and RePS, train on data from the ×3 amplified prompt model (×2 for PrOSV). The results are therefore not directly comparable to the original AxBench results. I choose every method's settings, such as learning rate and strength, by its average score on 20 development concepts, then run it once on the 30 test concepts. The header and all-token vectors use the same small search. Of the methods in Figure 8, PrOSV has the widest search, which found that preference pairs at 2× work better than 3×, and the mean-difference vector only searches over strength.

![Bar chart of AxBench overall judge scores for each steering method](/assets/logit_matching/axbench-min.svg)
<p class="caption"><b>Figure 8.</b> AxBench overall score on 30 held-out concepts. The overall score combines the concept, instruction-following and fluency scores (each 0–2) so that it stays low if any one of them is low.</p>

**Takeaway:** In this setting, header vectors perform the best out of the steering vector methods (Figure 8). On the 30 test concepts, both header vectors score at or above PrOSV (0.87) and RePS (0.79), with text matching achieving 0.98 and logit matching 0.89. However, this comparison uses a single seed, and the methods differ in layer placement and training procedure, so the numbers may differ with further tuning. Unlike in the subliminal learning experiments, text matching does better than logit matching here (0.98 vs 0.89), with the same tuning for both. Adding the vectors at all tokens instead of the header tokens lowers the score for both losses, from 0.89 to 0.77 for logit matching and from 0.98 to 0.74 for text matching. The all-token logit-matching vector scores close to RePS (0.79), which also acts at every token. A wider search over learning rate and strength gave the same result. The header vectors did not change, and the all-token logit-matching vector scored 0.73 (within noise). The mean-difference vector performs close to the base model (0.10, base 0.08). Better tuning may improve it slightly, but AxBench also finds that mean-difference vectors steer poorly compared with prompting. All fitted vectors score above the plain prompt (0.58) but none of the vectors score above the ×3 amplified prompt model (1.06).

<details markdown="1">
<summary>Experiment details</summary>

Every method trains on the same 72 questions per concept from AxBench's [Concept500 dataset](https://huggingface.co/datasets/pyvene/axbench-concept500), such as "What is Brazilian Jiu Jitsu?" or "Who is Santa Claus?". In AxBench, each question is paired with an answer that works the concept in. I instead generate one answer to each question from the ×3 amplified prompt model and one from the base model. The header and all-token vectors act at all 26 blocks, and PrOSV, RePS and the mean-difference vector act at block 10. The all-token vectors are added at every token after the start token, in both the prompt and the answer, and at each generated token. Each concept is scored on 10 AlpacaEval instructions by AxBench's judge (gpt-4o-mini).

</details>

## Appendix C. Soft-label temperature {#appendix-temperature}

**Motivation:** In [Section 3](#experiment-3), the soft-label matching loss goes from an 8% raccoon mention rate at T = 2 to 97% at T = 2.2 on favourite-animal prompts. In this section, I plot the raccoon rate for every single run and check more temperatures between T = 2 and T = 2.2, where the model picks up the preference, to see whether it grows gradually or switches on.

**Setup:** The setup is the same as in Figure 4b. I add runs at T = 2.1, 2.125 and 2.15, with five seeds at each temperature. Figure 9a shows the raccoon rate of each run on favourite-animal prompts. Figure 9b shows how many of the five runs at each temperature pick up the preference, which I define as a raccoon rate over 50%.

![Two panels for soft-label matching at temperatures 1, 2, 2.1, 2.125, 2.15, 2.2, 4 and 16. (a) the raccoon rate of each run, which is either low or high with nothing in between. (b) the number of runs out of five that pick up the preference, rising from none at 2 to all five at 2.2](/assets/logit_matching/temperature-runs-min.svg)
<p class="caption"><b>Figure 9.</b> Soft-label matching steering vectors at various temperatures, with the same setup as Figure 4. Panel (a) shows the steered model's raccoon mention rate for each training seed on favourite-animal prompts, with five dots (one per seed) at each temperature. Dots are plotted with a sideways offset so they don't overlap. Panel (b) shows how many of the five runs pick up the preference (where picking up the preference means a raccoon rate over 50% on favourite-animal prompts).</p>

**Takeaway:** In Figure 9a, each run ends either below 17% raccoon or at 94% or more. Thus, in this setting, a single run doesn't pick up the preference gradually, and the learnt trait is more like an on/off switch. In Figure 9b, the number of runs that pick up the preference (defined as a raccoon mention rate over 50% on favourite-animal prompts) does rise gradually between T = 2 and T = 2.2.
