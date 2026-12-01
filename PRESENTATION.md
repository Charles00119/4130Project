# Progressive Neuron Activation in Dense LLMs

Charles Wehbe &nbsp;·&nbsp; CSI 4130 &nbsp;·&nbsp; 11/30/2026

---

## Problem Statement
*Introduction*

A language model uses every neuron for every word, whether the word is easy or hard

That is wasted work on easy words, and it makes models expensive to run on small devices

Our question
- Can a model switch its neurons on a few at a time, most important first, and stop when the answer settles?
- Does the number of neurons a word needs tell us anything about that word?

---

## Overview of terms
*Introduction*

Token
- A word or a piece of a word. The model reads and writes one token at a time

Layer
- One step of processing. Our model has 24 of them, one after another

Neuron
- One small unit of computation inside a layer. Each layer has 8,192

Width
- Out of a layer's neurons, what share did this token use?

Threshold
- How strict the stopping rule is. Stricter means more neurons are used

Perplexity
- How well the model predicts text. Lower is better

AUROC
- How well a score separates wrong answers from right ones (1 is perfect and .5 is guessing)

---

## Goal
*Introduction*

Find out how many neurons a token needs in each layer

Check if harder tokens need more neurons

Check if the neuron count can flag wrong answers

And compare giving each token its own neuron count against giving every token the same count

---

## Prior Studies
*Background*

Using less of a model is well studied

Liu 2023 (Deja Vu)
- Showed that for a given input only some neurons matter, and trained a small predictor to pick them

Sun 2023 (Wanda)
- Scores what to remove by weight size times activation size. Our neuron ranking is the same idea at the neuron level

Schuster 2022 (CALM)
- Lets easy tokens skip whole layers. We keep every layer and change how much of each layer is used

Gap
- These decide ahead of time or need extra training. We ask if a simple stopping rule inside each layer is enough, with no training

---

## The Model and Data
*Methodology*

- The model is SmolLM2 1.7B Instruct from Hugging Face, open weights
- It runs fully on one local GPU (RTX 5090), nothing is trained
- WikiText, Wikipedia text used to rank the neurons and to measure perplexity
- GSM8K, 150 grade school math word problems
- TriviaQA, 500 trivia questions

---

## Overall Pipeline
*Methodology*

Rank
- For each layer, rank the neurons from most to least important, one time, using ordinary text

Activate
- For each token, switch neurons on in that order, a block of 512 at a time

Stop
- When the newest block barely changes the layer's output, stop. That count is the token's width

Compare
- Full model (dense), our method (adaptive), same count for every token (fixed), and randomly picked neurons (random)

Evaluate
- Perplexity, accuracy on math and trivia, AUROC for catching wrong answers, and real speed

---

## Demo
*Results*

Each column is a layer, each dot is a block of 512 neurons

- Purple is always on
- Green is what this token added
- Gray is switched off

Same question at a strict threshold, then looser ones, until the answer breaks

*(open the animation from `demo/recordings`)*

---

## Result 1: Adaptive beats fixed
*Results*

With the same number of neurons on average, letting each token choose is better than one count for everyone

<img src="report/figures/fig3_ppl_vs_width.png" width="560">

- At 80% of neurons, perplexity is 19.4 for adaptive and 24.7 for fixed (full model is 11.9)
- Random neurons break the model completely, so the ranking matters

---

## Result 2: But it does not match the full model
*Results*

<img src="report/figures/fig4_accuracy_vs_width.png" width="760">

- Using 93% of neurons, math accuracy drops from 44.7% to 25.3%
- Trivia drops from 37.6% to 31.4%
- Adaptive is still ahead of fixed, clearly on trivia (31.4% vs 22.2%)
- Math reasoning breaks much sooner than plain text does

---

## Result 3: Harder tokens do not need more neurons
*Results*

We expected hard tokens to use more neurons. Overall they do not

<img src="report/figures/fig2_width_vs_difficulty.png" width="760">

- Correlation between difficulty and width is +0.02, basically zero
- Middle layers show it a little, early and late layers show the opposite, and they cancel out

---

## Result 4: Can width catch wrong answers?
*Results*

<img src="report/figures/fig5_error_prediction.png" width="820">

- As one average number, no
- The pattern across all 24 layers does help on math, AUROC 0.77 against 0.63 for entropy
- On trivia it does not, 0.62 against 0.77 for entropy
- So it carries some signal, but it does not replace the usual confidence measures

---

## Result 5: No real speed up
*Results*

| Neurons kept | Tokens per second | On paper |
|---|---|---|
| 100% | 77.9 | 1.00x |
| 50% | 73.2 | 1.60x faster |
| 25% | 75.6 | 2.29x faster |

- For a model this small the time goes to software overhead, not the math
- So the savings show up on paper but not on the clock

---

## What we learned
*Conclusion*

- Spending neurons unevenly beats spending them evenly, and a simple stopping rule is enough to show it
- A model that was never trained for this tolerates very little, even 7% fewer neurons hurts
- Neuron count is not a general measure of how hard a token is
- The pattern across layers does say something about math mistakes

---

## Limitations and Future Work
*Conclusion*

Limitations
- One model, and only 150 math questions
- The adaptive method is simulated, it does not really skip the work
- No retraining to help the model cope with missing neurons

Future work
- Try larger models, where the savings could turn into real speed
- Train the model to expect neurons being switched on progressively
- Follow up on the layer pattern as a way to catch math mistakes

---

Code, report and animations: this repository &nbsp;·&nbsp; Report: [report/report.pdf](report/report.pdf)
