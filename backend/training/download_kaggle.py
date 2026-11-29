import urllib.request
import zipfile
import os
import io
from pathlib import Path

def download_dataset():
    token_file = Path.home() / '.kaggle' / 'access_token'
    if not token_file.exists():
        print("Error: ~/.kaggle/access_token not found.")
        return False
        
    token = token_file.read_text().strip()
    dataset_ref = "cashbowman/ai-generated-images-vs-real-images"
    target_dir = Path("data/kaggle_ai_vs_real")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = target_dir / "dataset.zip"
    
    # Download if zip not already present
    if not zip_path.exists():
        print(f"Downloading {dataset_ref} from Kaggle (approx 499MB)...")
        headers = {'Authorization': f'Bearer {token}', 'User-Agent': 'Kaggle/v1'}
        url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset_ref}"
        
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=300) as resp:
            total_size = int(resp.headers.get('Content-Length', 0))
            downloaded = 0
            block_size = 1024 * 1024  # 1MB
            
            with open(zip_path, 'wb') as f:
                while True:
                    chunk = resp.read(block_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = (downloaded / total_size) * 100
                        print(f"  Downloaded {downloaded / 1e6:.1f}MB / {total_size / 1e6:.1f}MB ({pct:.1f}%)...", end='\r')
                    else:
                        print(f"  Downloaded {downloaded / 1e6:.1f}MB...", end='\r')
                        
        print(f"\nDownload complete: {zip_path} ({zip_path.stat().st_size / 1e6:.1f}MB)")
    else:
        print(f"Zip already downloaded at {zip_path}")
        
    # Unzip
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)
    print(f"Extracted successfully to {target_dir}")
    
    # Count images
    real_count = len(list(target_dir.glob("**/Real/*.jpg")) + list(target_dir.glob("**/Real/*.png")) + list(target_dir.glob("**/real/*.jpg")) + list(target_dir.glob("**/real/*.png")) + list(target_dir.glob("**/Real_Images/*.jpg")) + list(target_dir.glob("**/Real_Images/*.png")))
    ai_count = len(list(target_dir.glob("**/Ai/*.jpg")) + list(target_dir.glob("**/Ai/*.png")) + list(target_dir.glob("**/ai/*.jpg")) + list(target_dir.glob("**/ai/*.png")) + list(target_dir.glob("**/Fake/*.jpg")) + list(target_dir.glob("**/Fake/*.png")) + list(target_dir.glob("**/Ai_Images/*.jpg")) + list(target_dir.glob("**/Ai_Images/*.png")))
    print(f"Dataset Summary: Found {real_count} real images and {ai_count} AI images.")
    return True

if __name__ == "__main__":
    download_dataset()
