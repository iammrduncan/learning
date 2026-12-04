# How an AI Writes a Reply

- **Canonical URL:** https://hackersintheloop.org/learn/topics/how-an-ai-writes-a-reply/
- **Collections:** how-ai-works
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [how-an-ai-writes-a-reply.pdf](how-an-ai-writes-a-reply.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=plLLBq09NQY
- **In Code Video:** https://www.youtube.com/watch?v=X3k9aeX1J5Y
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

What actually happens between hitting Enter and seeing an AI's reply, and why does it give a different answer the second time?

## Direct Answer

An AI model never outputs an answer. A tokenizer turns your text into numbered pieces, the model assigns a raw score to every possible next piece, softmax turns score gaps into chances, and an outer program loops one piece at a time using a picking rule until it sees a stop token.

## Key Takeaways

- The model never sees words: a tokenizer cuts your text into reusable pieces called tokens (often including the leading space), swaps each piece for a whole-number ID, and adds a hidden start token.
- One call to the model outputs 65,536 raw scores, not percentages and not text; calling the same model twice on the same laptop returns the exact same scores.
- Softmax runs outside the model to turn the gaps between raw scores into positive chances that add up to 100 percent, even when some scores are negative.
- A whole sentence takes a loop: the outer program picks one token, adds it to the input, and calls the model again until the model predicts the stop token (ID 7) and the outer program halts.
- Different replies come from the picking rule outside the model: greedy picking repeats the top token, sampling draws at random by the chances, and temperature stretches or flattens score gaps without changing the ranking.

## Chapters

- `00:00` **Chances, not an answer**: An AI model outputs chances across 65,536 next pieces rather than one answer, and four steps turn your prompt into a reply.
- `01:12` **Why AI doesn't read words**: The model cannot read text directly: a tokenizer cuts your prompt into reusable pieces with leading spaces attached, turns each piece into a whole-number ID, and places a hidden start token in front.
- `02:43` **From raw scores to chances**: One call to the model produces 65,536 fixed raw scores that can dip below zero, and softmax outside the model turns score gaps into positive chances totaling 100 percent.
- `04:43` **One piece at a time (and who hits stop)**: A full reply comes from an outer loop that picks one token, adds it to the prompt, and calls the model again until the model predicts stop token ID 7 and the outer program halts.
- `06:09` **Why the same model gives different replies**: Because the model's scores stay fixed for the same input, variety comes from the outer picking rule: sampling draws at random by the chances, and temperature divides scores before softmax without changing the ranking.

## Lesson Notes

### Intro: Chances, not an answer (1:12)

An AI model outputs chances across 65,536 next pieces rather than one answer, and four steps turn your prompt into a reply.

> A real AI model does not output "Paris" as an answer: it gives Paris 95 percent, and after a sleepless night it ranks "tired" eleventh.

### Lesson 1: Why AI doesn't read words (1:30)

The model cannot read text directly: a tokenizer cuts your prompt into reusable pieces with leading spaces attached, turns each piece into a whole-number ID, and places a hidden start token in front.

> The model receives six whole numbers for "The capital of France is", including one hidden start token you did not type.

### Lesson 2: From raw scores to chances (1:58)

One call to the model produces 65,536 fixed raw scores that can dip below zero, and softmax outside the model turns score gaps into positive chances totaling 100 percent.

> Paris scores 21, the lowest token scores minus 14, and softmax outside the model turns a 5-point lead into 95 percent.

### Lesson 3: One piece at a time (and who hits stop) (1:25)

A full reply comes from an outer loop that picks one token, adds it to the prompt, and calls the model again until the model predicts stop token ID 7 and the outer program halts.

> Eight separate calls wrote "The capital of France is Paris." The model predicted stop token ID 7; the outer program hit stop.

### Lesson 4: Why the same model gives different replies (2:24)

Because the model's scores stay fixed for the same input, variety comes from the outer picking rule: sampling draws at random by the chances, and temperature divides scores before softmax without changing the ranking.

> Greedy wrote "Where Coffee Meets Community"; a random draw on the same fixed model took a 2 percent first piece and wrote "Brewed Beats for Comfort."

### Lesson 5: In code: The next-token loop, softmax, and temperature in Python [In code] (2:32)

Stable max-shifted softmax, temperature scaling, greedy versus seeded weighted sampling, and a stop-ID generation loop fit in under 50 lines of plain Python and map directly onto real PyTorch inference.

> Naive exponential softmax crashes with `OverflowError` on real model score 21 at low temperature; subtracting the max fixes it in one line without changing a single probability.

## Key Terms

- **model**: A fixed calculation: token IDs go in, and one raw score for every possible next token comes out.
- **token**: A small piece of text, often a word or part of one, that the model reads and writes one at a time.
- **tokenizer**: The program that splits text into tokens and turns them into token IDs, and back again.
- **token id**: The whole number that stands for one token. The model only ever sees these numbers, never the text.
- **start token**: A hidden token, ID 1, placed before your text to mark the start of a sequence.
- **vocabulary**: Every token the model can score: 65,536 of them for this model.
- **scores**: The raw numbers the model gives every possible next token, also called logits.
- **softmax**: The step outside the model that turns raw scores into probabilities that are all positive and add up to one.
- **probability**: How likely a token is rated as the next one, from 0 to 1, shown here as a percent.
- **loop**: Call the model, pick one token, add it to the end of the input, and call again, until a stop token appears.
- **stop token**: The token that marks the end of a reply. Here it is ID 7, the end-of-turn marker. The outer program watches for it.
- **greedy**: A picking rule that always takes the most probable next token.
- **sampling**: A picking rule that draws the next token at random, weighted by its probability.
- **temperature**: A number every score is divided by before softmax. Below 1, the top token gets even more of the probability. Above 1, the chances spread out.
- **top-k**: A sampling rule that keeps only the k most probable tokens and draws from those.
- **seed**: A starting number that fixes a program's random draws, so a sampled run repeats on the same software.
