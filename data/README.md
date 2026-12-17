# Data

This project uses the **Amazon Reviews** dataset (McAuley et al., SIGIR 2015; He & McAuley, WWW 2016), category **Electronics**, in its 5-core version (every user and every product has at least 5 reviews), plus the product metadata. The data is not redistributed here.

1. Download `reviews_Electronics_5.json.gz` and `meta_Electronics.json.gz` from the dataset page (https://jmcauley.ucsd.edu/data/amazon/, "Electronics": 5-core reviews and metadata).
2. Put both files in `data/raw/amazon_electronics/`. Expected SHA-256 checksums:
   - `reviews_Electronics_5.json.gz` af3e7686df7ba4d1ea617197cc5e236c761367e86626c7d9246ac2fc79e36358
   - `meta_Electronics.json.gz` 4d01fff21369dabed5a893861cd0f72359a77971c69181d680a44faa55d91ac8
3. Run `python scripts/prepare_data.py` (about one minute). It drops products without a title, cuts titles to 80 characters, and writes the 200 fixed evaluation tasks (seed 42; users with at least 21 reviews) to `data/processed/`.
