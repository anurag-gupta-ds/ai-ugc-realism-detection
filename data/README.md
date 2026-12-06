# Data (not included)

The project used about 2,300 short clips of people: real phone-style videos collected from public channels and AI-generated videos from several generation tools, plus a private manifest that maps file names to classes and a locked test list. They are not shared because they come from other creators and tools.

To rebuild: collect your own real and AI clips (3 to 15 seconds, a person visible), rename them, and run `src/frame_extraction.py`, `src/feature_extraction_w25.py` and `src/extra_features_w25.py`. The notebook then builds the pool, the folds and the models.
