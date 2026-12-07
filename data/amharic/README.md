# Amharic data files

| File | What it is |
|---|---|
| `amharic_wordlist.csv` | 815 Amharic words a young child would know (205 verbs, 529 nouns, 81 adjectives), with the English words each was translated from. Built from the TinyStories word list: pruned with Gemini (wrong part of speech, culturally foreign, learned after age 6), translated with Gemini in Google AI Studio, then merged and de-duplicated. Input to `scripts/amharic/generate_stories.py --words`. |
| `wordlist_prune_prompt.txt`, `wordlist_translate_prompt.txt` | The two prompts given to Gemini in Google AI Studio to build the word list: one to prune the English words, one to translate the words that were kept. `{POS}` is the part of speech (verb, noun or adjective), `{N}` the number of words in the batch and `{WORDS}` the words, one per line. |
| `generation_prompt.txt` | The prompt template for story generation, with three example stories (attributed below). Input to `scripts/amharic/generate_stories.py --template`. |
| `natural_story_sources.csv` | One row per human-written Amharic children's story in the test set (66 stories): title, author, illustrator, translator, license, copyright holder and source site. Apart from the three examples in the prompt, the story texts are not in this repository, because some are licensed for non-commercial use only. To rebuild the test set, download the stories from the two sites below and run `scripts/amharic/extract_stories.py`; use `scripts/amharic/transcribe_screenshots.py` for books whose pages are images. |

The character names used in generation are in `scripts/amharic/names.csv`.

## The human-written test set

- The sources file lists 66 stories. The test set that was scored has 71 texts: four of the
  stories are present in a second version with different wording, and one is present twice
  with the same text. The five extra texts have no row in the sources file.
- All 66 stories are translations into Amharic.
- Three of the 66 are the example stories in `generation_prompt.txt`, so the model that wrote
  the synthetic corpus saw them.

## Sources of the human-written stories

- StoryWeaver (Pratham Books), https://storyweaver.org.in
- Storybooks African Languages / African Storybook, https://storybooksafricanlanguages.net/stories/am/

## Attribution for the example stories in `generation_prompt.txt`

The three example stories are used under their Creative Commons Attribution licenses. Their wording is unchanged. Two changes were made: each story's pages are merged into four paragraphs, and the punctuation is normalised.

| Example | Title | Author | Amharic translation | Illustrator | Copyright | License | Source |
|---|---|---|---|---|---|---|---|
| 1 | ገንፎ (Porridge) | Hlengiwe Zondi, Zimbili Dlamini | Hiruti ., Mezemir Girma | Catherine Groenewald | African Storybook Initiative | CC BY 4.0 | StoryWeaver |
| 2 | ቅጣት (Punishment) | Adelheid Marie Bwire | Dawit Girma | Melany Pietersen | African Storybook | CC BY 3.0 | Storybooks African Languages |
| 3 | ሙዝ ሻጩ ቶም (Tom the banana seller) | Humphreys Odunga | Dawit Girma | Zablon Alex Nguku | African Storybook | CC BY 4.0 | Storybooks African Languages |
