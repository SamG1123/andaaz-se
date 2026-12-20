#!/usr/bin/env python3
"""Sets up the AWS side of Andaaz Se: a private S3 bucket and the upload page as a Lambda function URL.

Safe to run again: whatever already exists is updated, not duplicated. The bucket name and the page's upload
key are kept in .env (git-ignored) as ANDAAZ_BUCKET and ANDAAZ_UPLOAD_KEY, so later runs reuse them.

  python scripts/deploy_aws.py                 # create or update everything, print the page link
  python scripts/deploy_aws.py --region us-east-1
  python scripts/deploy_aws.py --worker        # also run the worker on AWS Fargate, one container per upload

Without --worker, run the worker on this machine: python scripts/worker.py --bucket <the bucket it printed>
With --worker, every upload starts a Fargate container (S3 -> EventBridge -> ECS), so the page works from a phone
with no computer on. Needs Docker here to build the image.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_recipe  # noqa: E402  (load_env)

FUNCTION = "andaaz-se-page"
ROLE = "andaaz-se-page-role"
NAME = "andaaz-se"                        # VPC, cluster, repository
WORKER = "andaaz-se-worker"               # task family and container name
EXEC_ROLE, TASK_ROLE, EVENTS_ROLE = "andaaz-se-worker-exec", "andaaz-se-worker-task", "andaaz-se-events"
LOG_GROUP = "/ecs/andaaz-se-worker"
ECS_TRUST = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "ecs-tasks.amazonaws.com"},
                                                     "Action": "sts:AssumeRole"}]}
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
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{bucket}/results/*"},
            {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{bucket}",
             "Condition": {"StringLike": {"s3:prefix": ["uploads/*"]}}}]}))
    if fresh:
        time.sleep(12)  # a new role takes a few seconds before Lambda can use it
    return arn


def ensure_function(lam, role_arn: str, bucket: str, upload_key: str) -> str:
    env = {"Variables": {"BUCKET": bucket, "UPLOAD_KEY": upload_key, "MAX_MB": "500",
                         "DAILY_LIMIT": os.environ.get("ANDAAZ_DAILY_LIMIT", "10")}}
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


# ---------- the worker on Fargate ----------

def ensure_network(ec2) -> tuple[str, str]:
    """A small VPC with one public subnet, so the container can reach S3, Transcribe, Bedrock and ECR.
    Nothing can connect in: the security group has no inbound rules. All of this is free."""
    tag = [{"Key": "Name", "Value": NAME}]
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "tag:Name", "Values": [NAME]}])["Vpcs"]
    if vpcs:
        vpc = vpcs[0]["VpcId"]
    else:
        vpc = ec2.create_vpc(CidrBlock="10.20.0.0/16", TagSpecifications=[{"ResourceType": "vpc", "Tags": tag}])["Vpc"]["VpcId"]
        ec2.get_waiter("vpc_available").wait(VpcIds=[vpc])
        print(f"Created VPC {vpc}")
    igws = ec2.describe_internet_gateways(Filters=[{"Name": "attachment.vpc-id", "Values": [vpc]}])["InternetGateways"]
    if igws:
        igw = igws[0]["InternetGatewayId"]
    else:
        igw = ec2.create_internet_gateway(TagSpecifications=[{"ResourceType": "internet-gateway", "Tags": tag}])[
            "InternetGateway"]["InternetGatewayId"]
        ec2.attach_internet_gateway(InternetGatewayId=igw, VpcId=vpc)
    subnets = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc]}])["Subnets"]
    if subnets:
        subnet = subnets[0]["SubnetId"]
    else:
        zone = ec2.describe_availability_zones(Filters=[{"Name": "state", "Values": ["available"]}])[
            "AvailabilityZones"][0]["ZoneName"]
        subnet = ec2.create_subnet(VpcId=vpc, CidrBlock="10.20.1.0/24", AvailabilityZone=zone,
                                   TagSpecifications=[{"ResourceType": "subnet", "Tags": tag}])["Subnet"]["SubnetId"]
        ec2.modify_subnet_attribute(SubnetId=subnet, MapPublicIpOnLaunch={"Value": True})
    tables = ec2.describe_route_tables(Filters=[{"Name": "vpc-id", "Values": [vpc]},
                                                {"Name": "association.main", "Values": ["true"]}])["RouteTables"]
    table = tables[0]
    if not any(r.get("DestinationCidrBlock") == "0.0.0.0/0" for r in table["Routes"]):
        ec2.create_route(RouteTableId=table["RouteTableId"], DestinationCidrBlock="0.0.0.0/0", GatewayId=igw)
    groups = ec2.describe_security_groups(Filters=[{"Name": "vpc-id", "Values": [vpc]},
                                                   {"Name": "group-name", "Values": [WORKER]}])["SecurityGroups"]
    group = groups[0]["GroupId"] if groups else ec2.create_security_group(
        GroupName=WORKER, Description="Andaaz Se worker: outbound only", VpcId=vpc)["GroupId"]
    return subnet, group


def ensure_role_with(iam, name: str, trust: dict, managed: list[str], inline: dict | None) -> str:
    try:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
        iam.update_assume_role_policy(RoleName=name, PolicyDocument=json.dumps(trust))
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        print(f"Created role {name}")
    for m in managed:
        iam.attach_role_policy(RoleName=name, PolicyArn=m)
    if inline:
        iam.put_role_policy(RoleName=name, PolicyName=f"{name}-policy", PolicyDocument=json.dumps(inline))
    return arn


def worker_roles(iam, bucket: str, region: str, account: str) -> tuple[str, str, str]:
    execution = ensure_role_with(iam, EXEC_ROLE, ECS_TRUST,
                                 ["arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"],
                                 {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "logs:CreateLogGroup",
                                                                          "Resource": "*"}]})
    # What the pipeline itself may do: this bucket, Transcribe, and the Nova models.
    task = ensure_role_with(iam, TASK_ROLE, ECS_TRUST, [], {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": f"arn:aws:s3:::{bucket}/*"},
        {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{bucket}"},
        {"Effect": "Allow", "Action": ["transcribe:StartTranscriptionJob", "transcribe:GetTranscriptionJob"],
         "Resource": "*"},
        # Calling Bedrock models only (no training or setup). The "us." inference profiles send each call to a
        # US region with capacity, so the models there are allowed too.
        {"Effect": "Allow", "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
         "Resource": [f"arn:aws:bedrock:{region}:{account}:inference-profile/*",
                      "arn:aws:bedrock:us-*::foundation-model/*"]}]})
    events_trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "events.amazonaws.com"},
                                                            "Action": "sts:AssumeRole"}]}
    events = ensure_role_with(iam, EVENTS_ROLE, events_trust, [], {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": "ecs:RunTask",
         "Resource": f"arn:aws:ecs:{region}:{account}:task-definition/{WORKER}:*"},
        {"Effect": "Allow", "Action": "iam:PassRole", "Resource": [execution, task]}]})
    return execution, task, events


def push_image(ecr, region: str, run=subprocess.run) -> str:
    """Build the worker image with Docker and push it; returns the image by digest."""
    try:
        repo = ecr.describe_repositories(repositoryNames=[WORKER])["repositories"][0]
    except ecr.exceptions.RepositoryNotFoundException:
        repo = ecr.create_repository(repositoryName=WORKER, imageScanningConfiguration={"scanOnPush": False})["repository"]
        print(f"Created repository {WORKER}")
    # Storage is billed per GB-month: keep only the two newest images.
    ecr.put_lifecycle_policy(repositoryName=WORKER, lifecyclePolicyText=json.dumps({"rules": [{
        "rulePriority": 1, "description": "keep the two newest images",
        "selection": {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 2},
        "action": {"type": "expire"}}]}))
    uri = repo["repositoryUri"]
    token = ecr.get_authorization_token()["authorizationData"][0]
    user, password = base64.b64decode(token["authorizationToken"]).decode().split(":", 1)
    run(["docker", "login", "--username", user, "--password-stdin", token["proxyEndpoint"]],
        input=password, text=True, check=True, capture_output=True)
    run(["docker", "build", "--platform", "linux/amd64", "-t", f"{uri}:latest", str(ROOT)], check=True)
    run(["docker", "push", f"{uri}:latest"], check=True)
    digest = ecr.describe_images(repositoryName=WORKER, imageIds=[{"imageTag": "latest"}])["imageDetails"][0]["imageDigest"]
    return f"{uri}@{digest}"


def ensure_worker(session, bucket: str, region: str, image: str | None = None, model: str | None = None) -> None:
    model = model or os.environ.get("ANDAAZ_BEDROCK_MODEL") or "moonshotai.kimi-k2.5"
    account = session.client("sts").get_caller_identity()["Account"]
    subnet, group = ensure_network(session.client("ec2"))
    execution, task, events_role = worker_roles(session.client("iam"), bucket, region, account)
    logs = session.client("logs")
    try:
        logs.create_log_group(logGroupName=LOG_GROUP)
    except logs.exceptions.ResourceAlreadyExistsException:
        pass
    try:  # old logs are deleted after a week; without the permission they're kept (a few cents)
        logs.put_retention_policy(logGroupName=LOG_GROUP, retentionInDays=7)
    except Exception as e:
        print(f"  (logs kept without expiry: {str(e)[:90]})")
    image = image or push_image(session.client("ecr"), region)
    ecs = session.client("ecs")
    cluster = ecs.create_cluster(clusterName=NAME)["cluster"]["clusterArn"]  # returns the existing one if there
    # 4 vCPU / 8 GB: re-encoding and hand tracking both use the cores, so a run takes about half as long for
    # about the same price. Billed only while a video is being processed.
    taskdef = ecs.register_task_definition(
        family=WORKER, networkMode="awsvpc", requiresCompatibilities=["FARGATE"], cpu="4096", memory="8192",
        runtimePlatform={"cpuArchitecture": "X86_64", "operatingSystemFamily": "LINUX"},
        executionRoleArn=execution, taskRoleArn=task,
        containerDefinitions=[{
            "name": WORKER, "image": image, "essential": True,
            "environment": [{"name": "AWS_REGION", "value": region}, {"name": "AWS_DEFAULT_REGION", "value": region},
                            {"name": "ANDAAZ_BEDROCK_MODEL", "value": model},
                            # the stove used when the uploader doesn't describe one (set before deploying)
                            *([{"name": "ANDAAZ_KNOB", "value": os.environ["ANDAAZ_KNOB"]}]
                              if os.environ.get("ANDAAZ_KNOB") else [])],
            "logConfiguration": {"logDriver": "awslogs", "options": {
                "awslogs-group": LOG_GROUP, "awslogs-region": region, "awslogs-stream-prefix": "worker"}}}],
    )["taskDefinition"]["taskDefinitionArn"]
    print(f"Registered {taskdef.rsplit('/', 1)[1]}")
    # S3 tells EventBridge about new uploads; the rule starts one container per video.
    session.client("s3").put_bucket_notification_configuration(
        Bucket=bucket, NotificationConfiguration={"EventBridgeConfiguration": {}})
    ev = session.client("events")
    ev.put_rule(Name=f"{NAME}-upload", State="ENABLED", Description="Start the Andaaz Se worker for each upload",
                EventPattern=json.dumps({"source": ["aws.s3"], "detail-type": ["Object Created"],
                                         "detail": {"bucket": {"name": [bucket]},
                                                    "object": {"key": [{"prefix": "uploads/"}]}}}))
    command = ["python", "scripts/worker.py", "--bucket", bucket, "--region", region, "--key", "<key>"]
    # EventBridge puts the uploaded key in place of "<key>" when it starts the container.
    template = json.dumps({"containerOverrides": [{"name": WORKER, "command": command}]})
    ev.put_targets(Rule=f"{NAME}-upload", Targets=[{
        "Id": "worker", "Arn": cluster, "RoleArn": events_role,
        "EcsParameters": {"TaskDefinitionArn": taskdef, "TaskCount": 1, "LaunchType": "FARGATE",
                          "PlatformVersion": "LATEST",
                          "NetworkConfiguration": {"awsvpcConfiguration": {
                              "Subnets": [subnet], "SecurityGroups": [group], "AssignPublicIp": "ENABLED"}}},
        "InputTransformer": {"InputPathsMap": {"key": "$.detail.object.key"}, "InputTemplate": template}}])
    print(f"Uploads now start a Fargate container ({NAME} cluster); logs: CloudWatch {LOG_GROUP}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--worker", action="store_true", help="also run the worker on Fargate (needs Docker here)")
    args = p.parse_args(argv)
    make_recipe.load_env(str(ENV_FILE))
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
    if args.worker:
        ensure_worker(session, bucket, args.region)
    print(f"\nBucket:    {bucket}")
    print(f"Page:      {url}?key={upload_key}")
    print("Anyone can upload, up to ANDAAZ_DAILY_LIMIT (default 10) videos a day; "
          "your own link with ?key=<ANDAAZ_UPLOAD_KEY from .env> skips that limit.")
    if not args.worker:
        print(f"Worker:    python scripts/worker.py --bucket {bucket} --region {args.region}")


if __name__ == "__main__":
    main()
