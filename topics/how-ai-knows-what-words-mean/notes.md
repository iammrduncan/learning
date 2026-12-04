# How AI Knows What Words Mean

- **Canonical URL:** https://hackersintheloop.org/learn/topics/how-ai-knows-what-words-mean/
- **Collections:** how-ai-works, math-from-zero, model-internals
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [how-ai-knows-what-words-mean.pdf](how-ai-knows-what-words-mean.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=6vwvsVmgwtc
- **In Code Video:** https://www.youtube.com/watch?v=3ss_6cK7FIo
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

If an AI only sees numbers, how does it know "doctor" means "physician" and "Paris" goes with "France"?

## Direct Answer

An AI turns each token ID into a learned list of 1,024 unnamed numbers so related words sit close together regardless of spelling, updates those lists by context across 14 blocks, and runs one repeated operation, the dot product, across all 83 weight matrices to score 65,536 next tokens.

## Key Takeaways

- Each token ID is only an address: the embedding table turns token ID 5242 (' Paris') directly into row 5242, a list of 1,024 unnamed numbers chosen by training, with zero arithmetic yet.
- Exact text matching follows spelling ('big' looks like 'bag', 'doctor' looks like 'doctrine'), whereas learned number lists group meaning ('big'/'large' 0.55 vs. 'big'/'bag' 0.14; 'doctor'/'physician' 0.58 vs. 'doctor'/'doctrine' 0.13) and 14 blocks separate 'bank' by surrounding context.
- A dot product multiplies two equal-length lists pair by pair and adds up the votes: matching signs vote up, opposite signs vote down, and zeros abstain; Paris's raw score of 21.0 is literally one dot product of 1,024 pairs.
- Stacking rows into a matrix lets one repeated match-score operation do two jobs: ranking 65,536 vocabulary rows picks Paris, and keeping every row's answer turns one list into a new list (a projection, such as 1,024 numbers widening to 2,560) across all 83 of 83 weight matrices.
- Every weight inside a matrix costs one multiply-add per token: 229,638,144 multiply-adds per token across this model's 83 matrices, with 29 percent (67,108,864) spent in the 65,536-row output layer alone.
- In code, PyTorch stores weight matrices one row per output while the @ operator puts the input list first so it reads columns, which is why code writes x @ W.T and why transposing one square 1024x1024 matrix silently drops Paris from 95.2 percent to ' and' at 27.7 percent.

## Chapters

- `00:00` **How numbers capture meaning**: A real AI connects "doctor" to "physician" and "France" to "Paris" with zero hand-coded language rules, using lists of numbers and one repeated multiply-and-add operation.
- `01:15` **A word is a list of 1,024 numbers**: Each token ID is only a row address into one learned table: zero arithmetic happens yet, and training chose all 1,024 unnamed numbers in each row.
- `02:57` **Why lists of numbers beat text**: Exact text matching follows spelling ("big" looks like "bag"), whereas learned number lists group meaning ("big"/"large", "doctor"/"physician") and 14 blocks split "bank" by context.
- `04:56` **Multiply pairs, add them up**: A dot product multiplies two equal-length lists pair by pair and adds up the votes, and Paris's real score of 21.0 is literally one dot product of 1,024 pairs.
- `07:12` **One list against 65,536 rows**: Stacking rows into a matrix lets one operation rank all 65,536 next tokens to pick Paris and project one list into a new list across all 83 of 83 weight matrices.
- `09:20` **230 million multiply-adds per word**: Every weight in a matrix costs one multiply-add per token: about 230 million per token across 83 matrices, with 29 percent spent in the output layer alone.

## Lesson Notes

### Intro: How numbers capture meaning (1:15)

A real AI connects "doctor" to "physician" and "France" to "Paris" with zero hand-coded language rules, using lists of numbers and one repeated multiply-and-add operation.

> Inside a real AI model, "doctor" sits far closer to "physician" than to "doctrine", and "Paris" wins at 95 percent from one simple piece of arithmetic.

### Lesson 1: A word is a list of 1,024 numbers (1:41)

Each token ID is only a row address into one learned table: zero arithmetic happens yet, and training chose all 1,024 unnamed numbers in each row.

> Token ID 5242 does zero math: it points straight to row 5242, handing back 1,024 unnamed numbers that represent "Paris".

### Lesson 2: Why lists of numbers beat text (1:57)

Exact text matching follows spelling ("big" looks like "bag"), whereas learned number lists group meaning ("big"/"large", "doctor"/"physician") and 14 blocks split "bank" by context.

> Exact spelling says "big" looks like "bag" and "doctor" looks like "doctrine", while a real AI reverses both and splits "bank" by surrounding context.

### Lesson 3: Multiply pairs, add them up (2:14)

A dot product multiplies two equal-length lists pair by pair and adds up the votes, and Paris's real score of 21.0 is literally one dot product of 1,024 pairs.

> Matching signs vote up to +8, opposite signs vote down to -8, zeros abstain, and Paris's real score of 21.0 is literally one dot product of 1,024 pairs.

### Lesson 4: One list against 65,536 rows (2:07)

Stacking rows into a matrix lets one operation rank all 65,536 next tokens to pick Paris and project one list into a new list across all 83 of 83 weight matrices.

> Stack rows into a grid, run one dot product per row, and you reproduce all 65,536 next-word scores and all 83 of 83 weight matrices inside the model.

### Lesson 5: 230 million multiply-adds per word (1:47)

Every weight in a matrix costs one multiply-add per token: about 230 million per token across 83 matrices, with 29 percent spent in the output layer alone.

> Every learned weight costs one multiply-add per word: about 230 million per token, and one matrix alone, the output layer, eats 29 percent of all that work.

### Lesson 6: In code: Why PyTorch does x @ W.T (and the silent square-matrix bug) [In code] (3:39)

PyTorch stores weight matrices one row per output while the `@` operator puts the input list first so it reads columns, explaining batching, `(12x1024 and 2560x1024)`, `.T`, and the silent `(1024, 1024)` square-matrix bug.

> Flip one square 1024x1024 weight matrix in PyTorch: zero shape errors, identical shape, and Paris at 95.2% silently collapses to " and" at 27.7%.

## Key Terms

- **token**: A small piece of text, often a word or part of one, that the model reads and writes one at a time.
- **token id**: The whole number that stands for one token. The model only ever sees these numbers, never the text.
- **vocabulary**: Every token the model can score: 65,536 of them for this model.
- **scores**: The raw numbers the model gives every possible next token, also called logits.
- **vector**: A fixed-length list of numbers. Inside this model, every token is represented by a vector of 1,024 numbers.
- **embedding**: The starting list of 1,024 numbers the model looks up for a token ID from one big learned table, with no arithmetic yet.
- **closeness**: A number measuring how alike two lists of numbers are, from 1 (pointing the same way) through 0 (unrelated) to -1 (opposite).
- **context**: The other words surrounding a word in the same prompt.
- **dot product**: Multiply two equal-length lists pair by pair, then add up all the products. The single number you get scores how well the two lists match.
- **block**: One repeated stage inside the model that updates every token's list using the surrounding words. This model stacks 14 of them.
- **output layer**: The final stage of the model, which matches a token's finished list against every row of the vocabulary table to produce 65,536 raw scores.
- **matrix**: A rectangular grid of numbers arranged into rows and columns.
- **row**: One horizontal line of numbers across a grid. In a weight matrix, each row matches the input length and produces one output number.
- **weight matrix**: A grid of learned numbers inside the model. Every row matches the input list to produce one number of the output.
- **matrix multiplication**: Running one list against every row of a grid, taking one dot product per row, to produce a list of answers.
- **projection**: Using a weight matrix to turn one list of numbers into a new list, which can be longer, shorter, or the same length.
- **multiply-add**: One multiplication added into a running total. A dot product of 1,024 pairs takes 1,024 multiply-adds.
- **parameters**: The model's learned numbers, also called weights. Training sets them. Running the model only reads them.
- **batch**: Several independent prompts stacked into one array so a single model call processes them together.
- **column**: One vertical line of numbers running down a grid at the same slot in every row.
- **transpose**: The exact same grid read on its side so rows become columns and columns become rows, with no number changed. PyTorch writes it .T.
