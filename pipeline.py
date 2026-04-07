

import boto3
import time

# Create SageMaker client
client = boto3.client("sagemaker", region_name="us-east-1")

job_name = "loan-training-job-" + str(int(time.time()))

response = client.create_training_job(
    TrainingJobName=job_name,

    AlgorithmSpecification={
        "TrainingImage": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.0-1-cpu-py3",
        "TrainingInputMode": "File"
    },

    RoleArn="arn:aws:iam::537615203619:role/SageMakerExecutionRole",

    InputDataConfig=[
        {
            "ChannelName": "train",
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": "s3://loan-mlops-pranjal-123/data/",
                    "S3DataDistributionType": "FullyReplicated"
                }
            }
        }
    ],

    OutputDataConfig={
        "S3OutputPath": "s3://loan-mlops-pranjal-123/output/"
    },

    ResourceConfig={
        "InstanceType": "ml.m5.xlarge",
        "InstanceCount": 1,
        "VolumeSizeInGB": 10
    },

    StoppingCondition={
        "MaxRuntimeInSeconds": 3600
    },

    #  THIS IS THE IMPORTANT PART (your missing piece)
    HyperParameters={
        "sagemaker_program": "train.py",
        "sagemaker_submit_directory": "s3://loan-mlops-pranjal-123/code/source.tar.gz"
    }
)

print(" Training job started:", job_name)