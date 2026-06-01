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

