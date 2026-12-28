# exam-without-questions

Can you pass a test without reading the questions? This is the code behind the Stat Snacks video "How to Pass a Test You Know Nothing About". It takes about 42,000 real multiple choice questions, throws the question itself away, and trains a model on just the four answers to see if they give anything away.

The video: https://youtu.be/4_PiGORINzc

## Running it

Needs Python 3 with these:

```
pip install numpy scikit-learn xgboost joblib
```

Then get the questions, about 10 MB, and run it:

```
python download.py
python exam.py
```

The second one takes about a minute.

You can also give it four answers of your own and see what it thinks of each one:

```
python exam.py --ask "Paris" "Rome" "Oslo" "All of the above"
```

```
  56 in 100  All of the above
  16 in 100  Rome
  15 in 100  Paris
  13 in 100  Oslo
```

## What it prints

```
41,977 questions: school 7,468, college 12,632, spain 4,082, medical 17,795

Right answers out of 100                  questions
  always C                             24.8    41,977
  the longest answer                   28.3    41,977
  all of the above, when it's there    58.0     1,055
  none of the above, when it's there   14.0       871
  one of the two middle numbers        59.4     2,056
  the three rules together             29.5    41,977
  the model                            31.8    41,977

The model after so many trees
  1: 30.3, 2: 30.7, 3: 30.9, 5: 31.0, 8: 31.0, 12: 30.8, 20: 31.0, 35: 31.2, 60: 31.6, 100: 31.7, 150: 31.6, 200: 31.7, 250: 31.8, 300: 31.8

The model with the right answers shuffled: 25.5
The model on an exam it never trained on: school 27.5, college 30.5, spain 30.1, medical 28.2

Passing a quiz of 10 questions with 5 right, out of 100
  guessing           7.8
  the three rules   14.2
  the model         18.3
```

A random guess gets 25 out of 100. The numbers can move by a few tenths with another version of xgboost or scikit-learn.

The three rules are:

1. If "all of the above" is there, pick it.
2. If all the answers are numbers, pick one of the two in the middle.
3. If not, pick the longest answer, but never "none of the above".

## How it works

- Every answer gets 34 clues, like its place, its length next to the other three, whether it's "all of the above", where its number sits, and how many words it shares with the others. One more clue comes from a smaller model that only looks at which words are in the answer.
- The model is gradient boosting (XGBoost), 300 small flowcharts where each one tries to fix what the ones before it got wrong. It gives every answer a score and picks the highest.
- It's always tested on questions it didn't train on. There are five rounds, each one trains on four fifths of the questions and answers the last fifth.
- Questions that share two of their answers stay on the same side, so the model can't have seen a sister of the question it's answering.
- To check that nothing leaks, there's one run with the right answers shuffled, and it should land around 25.
- Only questions with four answers are used, and repeats are dropped. The "moral scenarios" part of MMLU is left out, because it has the same four answers every time.

## What it can't tell you

- How it would do on your exam. On a kind of exam it never trained on, it gets a few points less than on the ones it knows.
- If the tricks work on a teacher who knows them. "All of the above" is only in about 1,000 of the 42,000 questions, and somebody could easily write a test where it's never right.
- Anything about the questions, because it never sees them.

## Data

The questions aren't in this repo, download.py gets them from Hugging Face:

- [ARC](https://huggingface.co/datasets/allenai/ai2_arc), science exams from US schools, CC BY-SA 4.0
- [MMLU](https://huggingface.co/datasets/cais/mmlu), 57 subjects from high school to professional exams, MIT
- [HEAD-QA](https://huggingface.co/datasets/openlifescienceai/headqa), healthcare exams from Spain in English, from [dvilares/head_qa](https://huggingface.co/datasets/dvilares/head_qa), which is MIT
- [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), medical entrance exams from India, Apache 2.0. It has 180,000 questions, so this uses a random 20,000 of them.
