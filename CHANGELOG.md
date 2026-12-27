# Changes

## 0.2.0

- A search adds the scores for meaning and words instead of joining two rankings, and a long video needs more word hits
  than a short one. A video that is clearly closest in meaning, often one in another language, no longer loses to a long
  one with stray word hits. On 80 new test questions over 216 videos the right one came first 67 times instead of 47, and
  was in the first three 74 times instead of 61.
- `word_weight` now weighs scores, so an old value means something else. The default is 0.4.

## 0.1.0

- First version.
