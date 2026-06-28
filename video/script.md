# Parity: explainer video script

Narrated, about 102 seconds, 1920×1080. Order: problem → context → idea → results → takeaway.
Every number on screen and in the voiceover comes from `results/results.json` or `results/exploratory_udhr.json`. The Mark 1:1 counts (English 14, Amharic 65, Amharic with 1,000 Parity merges 15) are `o200k_base` counts and match the Colab notebook. The merge animation in scene 3 is an illustration.
Voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), voice "am_michael", run offline with kokoro-onnx. Music: synthesized, A minor, 120 BPM, ducked under the voice.

## 1. Problem
**On screen:** Mark 1:1 in English and Amharic, with one chip per token: 14 vs 65 on GPT-4o's tokenizer.

> Here is the same Bible verse, in English and in Amharic. GPT-4o's tokenizer needs fourteen tokens for the English, and sixty-five for the Amharic.
> Tokens are what you pay for, what you wait for, and what fills the context window. So some languages pay a tax.

## 2. Context
**On screen:** the premium of all 102 languages on GPT-4's and GPT-4o's tokenizers (log scale); the median goes 1.91× → 1.50×; 29% still pay double; Ojibwa 9.2× → 9.8×.

> We measured one hundred and two languages on four tokenizers. Moving from GPT-4's tokenizer to GPT-4o's cut the median tax from one point nine times to one point five.
> But the worst cases barely moved. Ojibwa still pays almost ten times, and twenty-nine percent of languages still pay double.

## 3. Idea
**On screen:** token chips merging into fewer, longer tokens on a frozen base; the logo; the pre-registration badge.

> Our idea: don't rebuild the tokenizer. Keep it frozen, and add a small set of merges learned from one language's own text.
> We call it Parity. And we wrote down what we expected before running it.

## 4. Results
**On screen:** held-out savings with 1,000 merges: high-tax languages −46.7% (median), lower-tax −17%, English −3.5%. Mark 1:1: English 14, Amharic 65 → 15. Then the out-of-domain check: −41% in domain vs −31% on the UDHR for the 10 high-tax languages with both texts; English 0%.

> With a thousand extra merges, the high-tax languages save forty-seven percent of their tokens on books held out from training. English saves three and a half.
> That Amharic verse drops from sixty-five tokens to fifteen. Almost exactly English.
> One honest catch: part of what the merges learn is vocabulary from the training text. On a different document, the saving falls from forty-one to thirty-one percent.

## 5. Takeaway and outro
> So spend vocabulary where the tax is, and learn it from your own text.
> Parity. The same words, the same token bill. Paper, code and Colab are open source.
