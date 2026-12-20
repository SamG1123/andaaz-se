#!/usr/bin/env python3
"""Sets up the AWS side of Andaaz Se: a private S3 bucket and the upload page as a Lambda function URL.

Safe to run again: whatever already exists is updated, not duplicated. The bucket name and the page's upload
key are kept in .env (git-ignored) as ANDAAZ_BUCKET and ANDAAZ_UPLOAD_KEY, so later runs reuse them.

  python scripts/deploy_aws.py                 # create or update everything, print the page link
  python scripts/deploy_aws.py --region us-east-1

Then run the worker on this machine: python scripts/worker.py --bucket <the bucket it printed>
"""
from __future__ import annotations

import argparse
import io
import json
import secrets
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_recipe  # noqa: E402  (load_env)

FUNCTION = "andaaz-se-page"
ROLE = "andaaz-se-page-role"
ENV_FILE = ROOT / ".env"


def save_env(key: str, value: str, path: Path = ENV_FILE) -> None:
    """Add or replace KEY=value in .env, keeping the other lines."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [ln for ln in lines if not ln.startswith(f"{key}=")] + [f"{key}={value}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def code_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "lambda" / "app.py", "app.py")
    return buf.getvalue()


def ensure_bucket(s3, bucket: str, region: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"Bucket s3://{bucket} already exists")
    except Exception:
        kw = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
        s3.create_bucket(Bucket=bucket, **kw)
        print(f"Created bucket s3://{bucket}")
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    # Uploaded videos and Transcribe's copies are not needed after a week; results stay.
    s3.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration={"Rules": [
        {"ID": f"expire-{p.strip('/').replace('/', '-')}", "Status": "Enabled", "Filter": {"Prefix": p},
         "Expiration": {"Days": 7}} for p in ("uploads/", "andaaz-se/")]})


def ensure_role(iam, bucket: str) -> str:
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
                                                     "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.get_role(RoleName=ROLE)["Role"]["Arn"]
        fresh = False
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust),
                              Description="Andaaz Se upload page")["Role"]["Arn"]
        fresh = True
        print(f"Created role {ROLE}")
    iam.attach_role_policy(RoleName=ROLE, PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
    # Only this bucket: hand out upload forms for uploads/, read results/ (and sign links to them).
    iam.put_role_policy(RoleName=ROLE, PolicyName="andaaz-se-bucket", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": "s3:PutObject", "Resource": f"arn:aws:s3:::{bucket}/uploads/*"},
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{bucket}/results/*"}]}))
    if fresh:
        time.sleep(12)  # a new role takes a few seconds before Lambda can use it
    return arn


def ensure_function(lam, role_arn: str, bucket: str, upload_key: str) -> str:
    env = {"Variables": {"BUCKET": bucket, "UPLOAD_KEY": upload_key, "MAX_MB": "500"}}
    try:
        lam.get_function(FunctionName=FUNCTION)
        lam.update_function_code(FunctionName=FUNCTION, ZipFile=code_zip())
        lam.get_waiter("function_updated_v2").wait(FunctionName=FUNCTION)
        lam.update_function_configuration(FunctionName=FUNCTION, Role=role_arn, Environment=env)
        print(f"Updated function {FUNCTION}")
    except lam.exceptions.ResourceNotFoundException:
        for attempt in range(5):  # the role may still be settling
            try:
                lam.create_function(FunctionName=FUNCTION, Runtime="python3.12", Handler="app.handler", Role=role_arn,
                                    Code={"ZipFile": code_zip()}, Timeout=15, MemorySize=256, Environment=env,
                                    Description="Andaaz Se upload page")
                break
            except lam.exceptions.InvalidParameterValueException:
                if attempt == 4:
                    raise
                time.sleep(8)
        print(f"Created function {FUNCTION}")
    lam.get_waiter("function_active_v2").wait(FunctionName=FUNCTION)
    try:
        url = lam.get_function_url_config(FunctionName=FUNCTION)["FunctionUrl"]
    except lam.exceptions.ResourceNotFoundException:
        url = lam.create_function_url_config(FunctionName=FUNCTION, AuthType="NONE")["FunctionUrl"]
    # A public function URL needs both permissions; the upload key in the page link keeps strangers out.
    for sid, action, extra in (("public-url", "lambda:InvokeFunctionUrl", {"FunctionUrlAuthType": "NONE"}),
                               ("public-url-invoke", "lambda:InvokeFunction", {"InvokedViaFunctionUrl": True})):
        try:
            lam.add_permission(FunctionName=FUNCTION, StatementId=sid, Action=action, Principal="*", **extra)
        except lam.exceptions.ResourceConflictException:
            pass  # already there
        except Exception as e:  # older APIs don't know InvokedViaFunctionUrl; the first permission is enough there
            if sid == "public-url":
                raise
            print(f"  (skipped {sid}: {str(e)[:120]})")
    return url


def set_cors(s3, bucket: str, page_url: str) -> None:
    """The page posts the video straight to S3 from the browser, so only the page's own origin may."""
    s3.put_bucket_cors(Bucket=bucket, CORSConfiguration={"CORSRules": [
        {"AllowedOrigins": [page_url.rstrip("/")], "AllowedMethods": ["POST"], "AllowedHeaders": ["*"]}]})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", default="us-east-1")
    args = p.parse_args(argv)
    make_recipe.load_env(str(ENV_FILE))
    import os
    import boto3

    session = boto3.Session(region_name=args.region)
    bucket = os.environ.get("ANDAAZ_BUCKET") or f"andaaz-se-{secrets.token_hex(4)}"
    upload_key = os.environ.get("ANDAAZ_UPLOAD_KEY") or secrets.token_urlsafe(12)
    save_env("ANDAAZ_BUCKET", bucket)
    save_env("ANDAAZ_UPLOAD_KEY", upload_key)

    s3 = session.client("s3")
    ensure_bucket(s3, bucket, args.region)
    role_arn = ensure_role(session.client("iam"), bucket)
    url = ensure_function(session.client("lambda"), role_arn, bucket, upload_key)
    set_cors(s3, bucket, url)
    print(f"\nBucket:    {bucket}")
    print(f"Page:      {url}?key={upload_key}")
    print("The key is in .env (ANDAAZ_UPLOAD_KEY); anyone with the link can upload, so share it carefully.")
    print(f"Worker:    python scripts/worker.py --bucket {bucket} --region {args.region}")


if __name__ == "__main__":
    main()
