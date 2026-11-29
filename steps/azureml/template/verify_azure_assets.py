import argparse
import json

from azure.ai.ml import MLClient
from azure.identity import AzureCliCredential


def main():
    parser = argparse.ArgumentParser(description="Verify an Azure ML run and model")
    parser.add_argument("--subscription-id", required=True)
    parser.add_argument("--resource-group", required=True)
    parser.add_argument("--workspace-name", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--model", default="forecasting-model-v1")
    parser.add_argument("--version", default="1")
    args = parser.parse_args()

    client = MLClient(
        AzureCliCredential(),
        args.subscription_id,
        args.resource_group,
        args.workspace_name,
    )
    job = client.jobs.get(args.job)
    model = client.models.get(args.model, version=args.version)
    result = {
        "job": {"name": job.name, "status": job.status},
        "model": {
            "name": model.name,
            "version": model.version,
            "type": model.type,
            "source_job": (model.tags or {}).get("source_job"),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
