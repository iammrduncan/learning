# bfloat16 vs. float16

- **Canonical URL:** https://hackersintheloop.org/learn/topics/bfloat16-vs-float16/
- **Collections:** how-ai-works, compression-and-quantization
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [bfloat16-vs-float16.pdf](bfloat16-vs-float16.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=oVCFoFab_FM
- **In Code Video:** https://www.youtube.com/watch?v=i3Dg3yAOHzk
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

If float16 is the exact same size as bfloat16 and matched 21 of 21 replies with 8x finer steps, why do modern AI models use bfloat16 instead?

## Direct Answer

Both float16 and bfloat16 use 16 bits per number, but float16 spends its budget on finer digits (stopping at 65,504 and zeroing tiny values) while bfloat16 keeps float32's huge range so training avoids loss scaling.

## Key Takeaways

- On 21 prompts in LFM2.5-230M, two-byte float16 matched four-byte float32 on all 21 replies (including colors), while same-size bfloat16 matched 15 of 21.
- Both formats divide the same 16 bits between digits and reach: float16 keeps about 4 significant digits (steps 8x finer than bfloat16) but stops at 65,504, while bfloat16 keeps about 3 digits and reaches a 39-digit number, nearly matching float32's reach.
- Past float16's ceiling, 70,000 quietly turns into infinity and nothing warns you; below its floor (~0.00000006), nonzero numbers underflow to 0.
- On LFM2.5-230M, activations stayed safe in float16 (largest 92.2 across 12 prompts), yet converting the stored weights to float16 changed 41,583 weights and zeroed 221.
- During training, tiny gradients underflow float16's floor and require loss scaling (which risks overflowing large numbers past 65,504); bfloat16 keeps float32's range directly, and models ship in the format they trained in.
- In code, bfloat16 splits its 16 bits 1+8+7 (the exact top half of a 32-bit float32), while float16 splits the same 16 bits 1+5+10.

## Chapters

- `00:00` **Same size, better replies, what is the catch?**: float16 takes the exact same two bytes per number as bfloat16, keeps eight times finer steps, and matched four-byte float32 on all 21 prompts against bfloat16's 15, raising a sharp puzzle: why do modern AI models use bfloat16?
- `01:25` **Digits against reach**: Both formats split the same two-byte budget between significant digits and reach: float16 keeps about four digits (steps 8x finer) and stops at 65,504, while bfloat16 keeps about three digits and reaches a 39-digit number like float32.
- `02:50` **Too big and too small**: Past float16's ceiling a number quietly becomes infinity and nothing warns you; LFM2.5 stays well below 65,504 when running, yet below float16's floor 221 of its learned weights vanish to zero and 41,583 lose detail.
- `04:35` **Why modern models ship in bfloat16**: During training, tiny adjustment numbers (gradients) fall below float16's floor and vanish unless engineers use fragile loss scaling against its 65,504 ceiling; bfloat16 reaches nearly as far as float32 directly, and models ship in the format they trained in.

## Lesson Notes

### Intro: Same size, better replies, what is the catch? (1:26)

float16 takes the exact same two bytes per number as bfloat16, keeps eight times finer steps, and matched four-byte float32 on all 21 prompts against bfloat16's 15, raising a sharp puzzle: why do modern AI models use bfloat16?

> Same 459 MB size as bfloat16, yet float16 matched the four-byte model on 21 of 21 prompts where bfloat16 matched 15.

### Lesson 1: Digits against reach (1:23)

Both formats split the same two-byte budget between significant digits and reach: float16 keeps about four digits (steps 8x finer) and stops at 65,504, while bfloat16 keeps about three digits and reaches a 39-digit number like float32.

> Same two bytes, two very different ceilings: float16 stops at 65,504 while bfloat16 reaches a 39-digit number.

### Lesson 2: Too big and too small (1:44)

Past float16's ceiling a number quietly becomes infinity and nothing warns you; LFM2.5 stays well below 65,504 when running, yet below float16's floor 221 of its learned weights vanish to zero and 41,583 lose detail.

> Loaded as float16, 221 of this model's learned weights vanish straight to zero and 41,583 lose precision, while nothing warns you.

### Lesson 3: Why modern models ship in bfloat16 (1:55)

During training, tiny adjustment numbers (gradients) fall below float16's floor and vanish unless engineers use fragile loss scaling against its 65,504 ceiling; bfloat16 reaches nearly as far as float32 directly, and models ship in the format they trained in.

> In float16 training, multiplying tiny gradients up by 1,000 saves them from underflow while pushing a value of 100 straight past 65,504 into infinity.

### Lesson 4: In code: Unpacking the 16 bits of bfloat16 and float16 [In code] (1:53)

A bfloat16 weight's 16 bits split 1+8+7 (sign, exponent, fraction) and are the exact top half of a 32-bit float32, which is why its reach matches float32; float16 splits the same 16 bits 1+5+10 for finer steps and a 65,504 ceiling.

> Paris's first learned weight is 1011110100000001 in bfloat16, and as a float32 it is those exact 16 bits followed by 16 zeros.

## Key Terms

- **floating point**: Storing a number as a few significant digits plus where the decimal point goes. Tiny and huge numbers keep the same number of digits.
- **bfloat16**: A two-byte floating-point format. It keeps about three significant digits.
- **float16**: Another two-byte floating-point format. It keeps about four significant digits, but stops at 65,504.
- **float32**: A four-byte floating-point format. It keeps about seven significant digits.
- **significant digits**: The digits of a number from its first nonzero digit on. Kept to three significant digits, 21.0286 is 21.0.
- **step**: The gap between a value a format can hold and the next one up.
- **range**: How far a format reaches: its largest value, and its smallest above zero.
- **infinity**: The value a floating-point number becomes when it is too big for its format. Code prints it as inf.
- **underflow**: A nonzero number too small for its format, so it becomes zero.
- **parameters**: The model's learned numbers, also called weights. Training sets them. Running the model only reads them.
- **gradients**: Small adjustment numbers computed during training that tell each weight which way to move.
- **loss scaling**: Multiplying tiny training updates up so they survive float16's floor, then dividing them back down before updating weights.
- **sign**: The first bit of a floating-point number: 0 for plus, 1 for minus.
- **exponent**: The bits that say where the point goes: which power of two the digits are multiplied by.
- **fraction**: The bits that hold the significant digits after the leading 1, which is not stored.
