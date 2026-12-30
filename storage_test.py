# storage_test.py - put one file into the S3-compatible store, list it, get it back, compare.
# Run from D:\rag-project:  python storage_test.py
import hashlib, os
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ENDPOINT = os.environ.get("S3_ENDPOINT", "http://127.0.0.1:8333")   # where the store listens
BUCKET = "case-docs"                                                 # name chosen by us
SOURCE = "demo_data/demo_case.txt"                                   # the demo's original text file
KEY = "source/demo_case.txt"                                         # the object's name inside the bucket

# 1) A client = a small helper that sends S3 web requests for us, signed with our key pair.
s3 = boto3.client(
    "s3",
    endpoint_url=ENDPOINT,
    aws_access_key_id=os.environ["S3_ACCESS_KEY"],        # read from the environment, not written in code
    aws_secret_access_key=os.environ["S3_SECRET_KEY"],
    region_name="us-east-1",                              # boto3 insists on one; a local store ignores it
    config=Config(s3={"addressing_style": "path"}),       # http://host/bucket/key, because localhost has no bucket.host names
)

# 2) Make the bucket (a second run finds it already there, which is fine).
try:
    s3.create_bucket(Bucket=BUCKET)
    print("created bucket:", BUCKET)
except ClientError as e:
    if e.response["Error"]["Code"] not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
        raise
    print("bucket already exists:", BUCKET)

# 3) PUT: upload the file as an object.
s3.upload_file(SOURCE, BUCKET, KEY)

# 4) LIST: what is in the bucket now?
for obj in s3.list_objects_v2(Bucket=BUCKET).get("Contents", []):
    print("object:", obj["Key"], "|", obj["Size"], "bytes")

# 5) GET: download it back and compare fingerprints (SHA-256) with the original.
s3.download_file(BUCKET, KEY, "storage_roundtrip.tmp")
def fingerprint(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
same = fingerprint(SOURCE) == fingerprint("storage_roundtrip.tmp")
os.remove("storage_roundtrip.tmp")
print("STORAGE OK" if same else "MISMATCH: the downloaded file differs")