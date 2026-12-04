# Size vs. Accuracy

- **Canonical URL:** https://hackersintheloop.org/learn/topics/size-vs-accuracy/
- **Collections:** how-ai-works, compression-and-quantization
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [size-vs-accuracy.pdf](size-vs-accuracy.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=pC35mk8Wuqo
- **In Code Video:** https://www.youtube.com/watch?v=lAnC7XlGjYE
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

The same AI model takes 919 MB, 459 MB, or 230 MB. Why not always use the smallest, and what do smaller versions actually lose?

## Direct Answer

Fewer bytes per weight shrink a model file directly, but the distinct values each number can hold collapse far faster, turning close word scores into ties and breaking naive one-byte storage.

## Key Takeaways

- Halving the bytes per number halves the file (919 MB to 459 MB to 230 MB), but each number's choices drop from about 4.3 billion to at most 65,536 to 256.
- Learned numbers span from less than a billionth to 3.89 (and working numbers reach 73), so evenly spaced values either miss the big ones or wipe out millions of small ones.
- Floating point keeps about three significant digits in two-byte bfloat16, spacing values an eighth apart near 21 so Paris's precise score of 21.0286 is stored as 21.
- Running totals stay in four-byte float32 and round once at the end, because a two-byte running total stalls at 256 and drops Paris's score to 19.875.
- On 21 prompts, two bytes changed 6 of 474 comparable picks and 6 of 21 replies; four of those six splits happened at exact rounding ties such as ' well', ' commonly', and ' classic' all landing on 21.375.
- One uniform 256-value one-byte grid across the model's weight spread wipes out nearly half the weights and crowds 99 percent into five values; real one-byte quantization uses separate scales for small groups.

## Chapters

- `00:00` **919 MB, 459 MB, or 230 MB**: Fewer bytes per number make a model smaller, but each number can hold fewer values and gets rounded more; at two bytes per number, rounding changed 6 of 21 replies.
- `01:32` **Fewer bytes, fewer values, and why even spacing fails**: Halving bytes divides each number's possible values by 256 (from at most 65,536 to 256), and evenly spaced grids fail because the model's numbers run from less than a billionth to 73.
- `03:04` **Floating point: three digits everywhere**: Floating point keeps a fixed count of significant digits and moves the decimal point, so steps grow with the number; in bfloat16, values near 21 sit an eighth apart and round Paris's 21.0286 to 21.
- `04:36` **Why sums stay in four bytes**: A two-byte running total stalls at 256 (even count of steps) and drops Paris's score to 19.875, so on this laptop the model sums in four-byte float32 and rounds once at the end.
- `06:16` **When rounding changes a reply**: Two-byte rounding changed only 6 of 474 comparable picks, yet redirected 6 of 21 replies; on `"Name three colors."`, three close scores rounded to an exact tie at 21.375 and `' well'` beat `' commonly'` by vocabulary order.
- `08:07` **The file to the byte, and what one byte breaks**: The model file is exactly 459,401,112 bytes; stretching one naive 256-value grid across the weights wipes out nearly half of them, and stripping detail bits breaks Paris, which is why real one-byte models use grouped quantization.

## Lesson Notes

### Intro: 919 MB, 459 MB, or 230 MB (1:32)

Fewer bytes per number make a model smaller, but each number can hold fewer values and gets rounded more; at two bytes per number, rounding changed 6 of 21 replies.

> The exact same AI model takes about 919 MB at four bytes per number, 459 MB at two bytes, and 230 MB at one byte.

### Lesson 1: Fewer bytes, fewer values, and why even spacing fails (1:31)

Halving bytes divides each number's possible values by 256 (from at most 65,536 to 256), and evenly spaced grids fail because the model's numbers run from less than a billionth to 73.

> An evenly spaced two-byte ruler wide enough to reach 98 turns 5.4 percent of this model's learned numbers into zero.

### Lesson 2: Floating point: three digits everywhere (1:31)

Floating point keeps a fixed count of significant digits and moves the decimal point, so steps grow with the number; in bfloat16, values near 21 sit an eighth apart and round Paris's 21.0286 to 21.

> Near 21, bfloat16 values sit an eighth apart, so Paris's precise score of 21.0286 snaps straight to 21.

### Lesson 3: Why sums stay in four bytes (1:38)

A two-byte running total stalls at 256 (even count of steps) and drops Paris's score to 19.875, so on this laptop the model sums in four-byte float32 and rounds once at the end.

> Summed in two bytes instead of four, Paris's score drops from 21 to 19.875 and the runners-up scramble their order.

### Lesson 4: When rounding changes a reply (1:50)

Two-byte rounding changed only 6 of 474 comparable picks, yet redirected 6 of 21 replies; on `"Name three colors."`, three close scores rounded to an exact tie at 21.375 and `' well'` beat `' commonly'` by vocabulary order.

> Three words tied at exactly 21.375 in two bytes, and `' well'` beat higher-scoring `' commonly'` only because it sits earlier in the vocabulary.

### Lesson 5: The file to the byte, and what one byte breaks (1:51)

The model file is exactly 459,401,112 bytes; stretching one naive 256-value grid across the weights wipes out nearly half of them, and stripping detail bits breaks Paris, which is why real one-byte models use grouped quantization.

> Stretching one 256-value one-byte grid across this model's weights crowds 99 percent of them into just 5 values and wipes out nearly half to zero.

### Lesson 6: In code: Safetensors, float32 sums, argmax ties, and 1-byte scales [In code] (3:38)

Four short Python scripts audit a safetensors header without loading weights, verify four-byte float32 accumulation, diagnose bfloat16 argmax ties, and compare global versus per-64 grouped one-byte quantization.

> Three lines of standard Python read a 459 MB safetensors header without PyTorch, and three more lines show why per-64 grouped scales rescue a half-wiped-out row.

## Key Terms

- **parameters**: The model's learned numbers, also called weights. Training sets them. Running the model only reads them.
- **number format**: The rule that says which value each pattern of bits stands for. Code calls it the dtype.
- **token**: A small piece of text, often a word or part of one, that the model reads and writes one at a time.
- **scores**: The raw numbers the output layer gives every possible next token, also called logits.
- **bit**: The smallest thing a computer stores: a 0 or a 1.
- **byte**: Eight bits. Two bytes are sixteen bits.
- **step**: The gap between a value a format can hold and the next one up.
- **range**: How far a format reaches: its largest value, and its smallest above zero.
- **significant digits**: The digits of a number from its first nonzero digit on. Kept to three significant digits, 21.0286 is 21.0.
- **floating point**: Storing a number as a few significant digits plus where the decimal point goes. Tiny and huge numbers keep the same number of digits.
- **bfloat16**: A two-byte floating-point format. It keeps about three significant digits.
- **rounding**: Replacing a number with the nearest value its format can hold.
- **dot product**: Multiply two equal-length lists pair by pair, then add up the products. The one number you get scores how well the two lists match.
- **float32**: A four-byte floating-point format. It keeps about seven significant digits.
- **vocabulary**: Every token the model can score: 65,536 of them for this model.
- **quantization**: Packing weights into fewer bytes by giving small groups of numbers their own scale, instead of one ruler for the whole model.
