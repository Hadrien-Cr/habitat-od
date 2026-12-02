"""IMPRINT's web-image scraper: downloads Bing Images results for a query, deduplicated by content hash."""
import hashlib
import os
import time

from icrawler.builtin import BingImageCrawler
from tqdm import tqdm


# Pasted from third_party/IMPRINT/static_baselines/utils/scrape_img.py (save_dir default dropped, icrawler imported above,
# Bing instead of Google: icrawler's Google Images parser no longer parses Google's result pages).
def run_crawler(query, num_images, save_folder, file_idx_offset):
    crawler = BingImageCrawler(storage={'root_dir': save_folder})
    crawler.crawl(keyword=query, max_num=num_images, file_idx_offset=file_idx_offset)

def get_unique_count_and_remove_duplicates(save_folder):
    unique_hashes = {}
    files = [f for f in os.listdir(save_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for f in files:
        path = os.path.join(save_folder, f)
        try:
            with open(path, 'rb') as file:
                file_hash = hashlib.md5(file.read()).hexdigest()
            if file_hash in unique_hashes:
                os.remove(path)
            else:
                unique_hashes[file_hash] = path
        except Exception as e:
            print(f"Error processing file {f}: {e}")
    return len(unique_hashes)

def download_google_images(query, num_images, save_dir, extra_tries = 1):
    current_path = os.getcwd()
    query_dir = os.path.join(current_path, save_dir, query)
    os.makedirs(query_dir, exist_ok=True)

    unique_count = get_unique_count_and_remove_duplicates(query_dir)
    file_idx_offset = unique_count
    pbar = tqdm(total=num_images, desc=f"Downloading {query}", unit="img")
    pbar.update(unique_count)

    n_tries = 0
    while unique_count < num_images:
        remaining = num_images - unique_count
        run_crawler(query, remaining, query_dir, file_idx_offset)
        time.sleep(2)
        new_unique_count = get_unique_count_and_remove_duplicates(query_dir)
        pbar.update(new_unique_count - unique_count)

        if new_unique_count == unique_count:
            n_tries += 1
            if n_tries >= extra_tries:
                print(f"No image could be found! Aborting...")
                return

        unique_count = new_unique_count
        file_idx_offset = unique_count

    pbar.close()
    print(f"Download complete for query: {query}! Saved at: {query_dir}")
