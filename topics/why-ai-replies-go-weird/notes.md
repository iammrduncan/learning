# Why AI Replies Go Weird

- **Canonical URL:** https://hackersintheloop.org/learn/topics/why-ai-replies-go-weird/
- **Collections:** how-ai-works
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [why-ai-replies-go-weird.pdf](why-ai-replies-go-weird.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=bxzdxS4Gmgg
- **In Code Video:** https://www.youtube.com/watch?v=DsHAr5fJFyE
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

If the model's learned numbers didn't change, why did the exact same prompt suddenly break or double in length?

## Direct Answer

Around an AI model's frozen weights sits an unlearned shell: hidden start tokens, chat templates with turn markers, and shipped default settings. Dropping one invisible token, omitting turn markers, or missing an unread repetition penalty can wreck or double a reply without changing a single learned weight.

## Key Takeaways

- The model computes on the exact token IDs it receives, never the English text a human reads: dropping hidden start token ID 1 on 'The capital of France is' sends 'Paris' from 95.22 percent (rank 1) down to rank 331, leaving a 33.5 percent tie between end-of-turn and 'is'.
- Chat models expect messages wrapped in turn markers: sending 'What is the capital of France?' as plain text produces line breaks ('  \n' at 50 percent), while wrapping it in a chat template puts 'The' at 99 percent.
- Typing turn markers like <|im_end|><|im_start|>assistant inside a user message turns directly into real control IDs 7 and 6; blocking or escaping typed markers is the app's job, not the model's.
- A shipped settings file (generation_config.json) merges default picking rules into every generate call: its silent 1.05 repetition penalty nudges an already-used closing quote from 22.88 down to 21.79 (below the colon at 22.12), stretching a greedy coffee slogan from 8 tokens to 17.
- The separate blueprint file (config.json) holds fixed structural sizes and zero learned numbers: unlike picking settings, editing 2,560 to 3,072 cannot resize the model and makes its weights refuse to load.

## Chapters

- `00:00` **Same model, three broken replies**: Without changing a single learned number, three unlearned pieces sitting around a model can wreck or double its reply: a hidden start token, a chat template, and an unread settings file.
- `01:17` **One invisible token breaks Paris**: Because the model computes on the exact token IDs it receives rather than human-readable text, dropping the hidden start token (ID 1) on "The capital of France is" knocks Paris from 95 percent (rank 1) down to rank 331.
- `03:06` **Plain text versus chat templates**: A chat template wraps your prompt in turn markers before tokenizing, flipping a plain question from line breaks (50 percent) to "The" (99 percent), and typing those markers inside a user message injects real control IDs 7 and 6.
- `05:08` **The unread settings file**: A shipped settings file merges a silent 1.05 repetition penalty into generation calls, knocking an already-used closing quote below a colon and stretching a greedy slogan from 8 to 17 tokens, whereas the separate config file sets fixed structural sizes and refuses edits.

## Lesson Notes

### Intro: Same model, three broken replies (1:17)

Without changing a single learned number, three unlearned pieces sitting around a model can wreck or double its reply: a hidden start token, a chat template, and an unread settings file.

> Same learned numbers, zero weights touched, yet three tiny invisible shifts broke Paris, returned blank lines, and doubled a slogan from 8 tokens to 17.

### Lesson 1: One invisible token breaks Paris (1:48)

Because the model computes on the exact token IDs it receives rather than human-readable text, dropping the hidden start token (ID 1) on "The capital of France is" knocks Paris from 95 percent (rank 1) down to rank 331.

> Drop one hidden token nobody typed, and Paris plunges from 95 percent (rank 1) all the way to rank 331.

### Lesson 2: Plain text versus chat templates (2:01)

A chat template wraps your prompt in turn markers before tokenizing, flipping a plain question from line breaks (50 percent) to "The" (99 percent), and typing those markers inside a user message injects real control IDs 7 and 6.

> Send "What is the capital of France?" plain and the model predicts blank line breaks; wrap it in turn markers and "The" jumps to 99 percent.

### Lesson 3: The unread settings file (2:28)

A shipped settings file merges a silent 1.05 repetition penalty into generation calls, knocking an already-used closing quote below a colon and stretching a greedy slogan from 8 to 17 tokens, whereas the separate config file sets fixed structural sizes and refuses edits.

> A five-percent penalty from a file nobody opened pushed one closing quote under a colon and doubled a greedy slogan from 8 tokens to 17.

### Lesson 4: In code: Inspecting token IDs, chat templates, and config mismatches [In code] (2:13)

In Python and PyTorch, you can verify exact token IDs and control-marker injection, inspect and override merged `generation_config` defaults (including negative-score repetition penalties), and confirm why editing `config.json` fails to load weights.

> Five lines of Python expose injected control IDs 7 and 6, show why negative scores multiply under repetition penalty, and trigger a real PyTorch config mismatch.

## Key Terms

- **parameters**: The model's learned numbers, also called weights. Training sets them. Running the model only reads them.
- **token**: A small piece of text, often a word or part of one, that the model reads and writes one at a time.
- **token id**: The whole number that stands for one token. The model only ever sees these numbers, never the text.
- **tokenizer**: The program that splits text into tokens and turns them into token IDs, and back again.
- **start token**: A hidden token, ID 1, placed before your text to mark the start of a sequence.
- **special token**: A token that marks structure, like the start of text or the end of a turn, instead of ordinary words.
- **chat template**: The wrapper that puts turn markers and special tokens around your message before tokenizing, so a chat model knows whose turn it is.
- **stop token**: The token that marks the end of a reply. Here it is ID 7, the end-of-turn marker. The outer program watches for it.
- **scores**: The raw numbers the model gives every possible next token, also called logits.
- **greedy**: A picking rule that always takes the most probable next token.
- **settings file**: The file shipped beside a model that sets default picking rules and the stop token.
- **repetition penalty**: A setting that lowers the score of any token already present in the prompt or reply so far, making repeats less likely.
- **config**: The blueprint file shipped beside a model that sets the fixed sizes of its learned tables and blocks. It holds no learned numbers.
