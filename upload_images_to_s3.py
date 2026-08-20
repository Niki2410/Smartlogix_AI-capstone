

import boto3
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

BUCKET_NAME = "smartlogix-drone-images-irene"
LOCAL_DATA_ROOT = Path("data/drone_damage")  # adjust if your path differs

s3 = boto3.client(
    "s3",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name="ap-south-1",
)


def upload_all_images():
    if not LOCAL_DATA_ROOT.exists():
        print(f"ERROR: {LOCAL_DATA_ROOT} not found. Adjust LOCAL_DATA_ROOT in this script.")
        return

    image_extensions = {".jpg", ".jpeg", ".png"}
    uploaded_count = 0
    failed_count = 0

    for file_path in LOCAL_DATA_ROOT.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in image_extensions:
            # preserve relative folder structure as the S3 "key" (path)
            relative_path = file_path.relative_to(LOCAL_DATA_ROOT)
            s3_key = f"drone_damage/{relative_path.as_posix()}"

            try:
                s3.upload_file(str(file_path), BUCKET_NAME, s3_key)
                uploaded_count += 1
                if uploaded_count % 20 == 0:
                    print(f"  Uploaded {uploaded_count} images so far...")
            except Exception as e:
                print(f"  FAILED: {file_path} -> {e}")
                failed_count += 1

    print(f"\nDone. Uploaded: {uploaded_count}, Failed: {failed_count}")
    print(f"Images are now at: s3://{BUCKET_NAME}/drone_damage/")


if __name__ == "__main__":
    upload_all_images()