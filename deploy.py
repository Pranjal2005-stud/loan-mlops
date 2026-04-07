import boto3
import time

region = "us-east-1"
sm = boto3.client("sagemaker", region_name=region)

role_arn = "arn:aws:iam::537615203619:role/SageMakerExecutionRole"

model_data = "s3://loan-mlops-pranjal-123/output/loan-training-job-1775575423/output/model.tar.gz"

model_name = "loan-model-" + str(int(time.time()))

# 1. Create Model
sm.create_model(
    ModelName=model_name,
    ExecutionRoleArn=role_arn,
    PrimaryContainer={
        "Image": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.0-1-cpu-py3",
        "ModelDataUrl": model_data
    }
)

print(" Model created:", model_name)

# 2. Endpoint Config
config_name = model_name + "-config"

sm.create_endpoint_config(
    EndpointConfigName=config_name,
    ProductionVariants=[
        {
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InstanceType": "ml.m5.large",
            "InitialInstanceCount": 1
        }
    ]
)

print(" Endpoint config created")

# 3. Create Endpoint
endpoint_name = model_name + "-endpoint"

sm.create_endpoint(
    EndpointName=endpoint_name,
    EndpointConfigName=config_name
)

print(" Endpoint creating:", endpoint_name)