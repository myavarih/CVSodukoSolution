2026-06-01:

first thing, I went searching for nice datasets (pictures of sudoku tables):

I didn't find any persian datasets so I think we can later take some pictures ourselves or find scattered pictures online

but for english ones: https://github.com/wichtounet/sudoku_dataset/tree/master this is a great dataset (not so easy) but lacks generative ones  and easy ones! (I guess mixed ones won't be of use but if we can separate main numbers on the table from written ones it can be used for a nice bonus to possibly correct wrong numbers written)

https://universe.roboflow.com/iatopics/segmentation_sudokus/browse?queryText=&pageSize=50&startingIndex=0&browseQuery=true & https://universe.roboflow.com/puzzles/puzzles-vdcc5 -> here some harder datasets can be found to use as bonus

https://github.com/francois-rozet/sudoku/tree/master -> this one has nice generated data that can be used as a reference

https://www.researchgate.net/publication/384663211_Perception-based_constraint_solving_for_sudoku_images/fulltext/67017236f599e0392fbc1956/Perception-based-constraint-solving-for-sudoku-images.pdf?_tp=eyJjb250ZXh0Ijp7ImZpcnN0UGFnZSI6Il9kaXJlY3QiLCJwYWdlIjoicHVibGljYXRpb25Eb3dubG9hZCIsInByZXZpb3VzUGFnZSI6Il9kaXJlY3QifX0 -> this is a paper I found that can be helpful - will read it and take notes

https://github.com/psymbio/sudoku-solver/tree/main -> this has some easy data too

https://www.academia.edu/7799368/A_new_method_for_perspective_correction_of_document_images?auto=download & https://arxiv.org/pdf/2104.06815 & https://github.com/fh2019ustc/Awesome-Document-Image-Rectification -> these contain interesting methods about making an angled or bent document pictures and make nice flat document pictures, may be useful in phase 1 and bonus

so the current approach is to gather data from all those sources and try to use Classical CV to achieve good results and tune parameters

so the next immediate task is to build the dataset

--------------------

2026-06-02:

I cleaned up the data layout so it feels like one project instead of three random datasets sitting next to each other.

What I ended up doing:

- moved the first Sudoku dataset into `data/raw/sudoku/source_01_first_dataset/`
- moved the third Sudoku dataset into `data/raw/sudoku/source_02_third_dataset/`
- put the first dataset `.dat` labels in `manifests/` and left only `.jpg` files in `images/`
- kept the third dataset as phase 1 only, plus a separate manual-test bundle
- left phase 2 digit folders empty for now, because MNIST and other digit sets will be loaded later

The phase 1 split is now built from a mix of the first and third datasets:

- `train`
- `val`
- `test`

I also wrote a `split_map.csv` so I can see where every image came from.

One thing I noticed while checking the labels: the first dataset has one missing outline row, so `image103.jpg` has no entry in `outlines_sorted.csv`. That means any accuracy code later needs to skip or flag missing labels instead of assuming every image has a clean target.

For phase 1, the metric is going to need to handle two label styles:

- the first dataset gives me 4-corner outline labels
- the third dataset gives me a box around the Sudoku region

So I should not pretend those are the same thing. The score can be shared, but it needs separate reporting per source.

For phase 2, the plan is still:

- use phase 1 crops/results from the first dataset
- train a CNN
- add MNIST and other public digit datasets later

I am not bringing in other datasets right now. The current scope is already enough to build the pipeline properly.

What still needs to happen next:

- write the phase 1 accuracy function
- add phase 1 logic and try to optimize it

The main point now is that the project has a cleaner shape, and I can work from one data tree instead of jumping around between dataset folders.


the data directory structue: 


