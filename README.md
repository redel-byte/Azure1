# Hourly Electricity Demand Forecasting on Azure

This project forecasts hourly electricity demand in megawatts from PJME readings. It validates the original CSV, copies it into Azure Data Lake Storage Gen2 with Azure Data Factory, and uses Azure Machine Learning to train, evaluate, register, and run the forecasting model. The final section shows how to automate those steps with GitHub Actions.

The 27 November 2026 redeployment verified ingestion, training, model registration, and batch inference. The Azure screenshots below come from the original setup and the Classic Designer draft. Links to the later v2 jobs identify the completed cloud runs. The GitHub Actions template has been tested locally with simulated Azure CLI responses and still needs cloud configuration.

[1. Local analysis](#1-run-the-local-analysis) · [2. Azure storage](#2-create-the-azure-resources-and-upload-the-csv) · [3. Ingestion](#3-copy-the-file-with-azure-data-factory) · [4–5. Azure ML setup](#4-configure-azure-machine-learning) · [6. Training](#6-train-and-evaluate-the-model) · [7. Model registry](#7-register-the-model) · [8. Inference](#8-run-batch-inference) · [9. Automation](#9-push-the-templates-and-automate-the-workflow) · [10. Template index](#10-template-and-evidence-index)

```mermaid
flowchart LR
  CSV["Original CSV"] --> Incoming["ADLS Gen2 incoming"]
  Incoming --> Copy["ADF Copy Data"]
  Copy --> Raw["ADLS Gen2 raw"]
  Raw --> Train["Azure ML training and evaluation"]
  Train --> Registry["Azure ML Model Registry"]
  Raw --> Inference["Azure ML batch inference"]
  Registry --> Inference
  Request["Forecast timestamps CSV"] --> Inference
  Inference --> Predictions["predictions.csv"]
```

## 1. Run the local analysis

1. Install Git and `uv`. The project uses Python 3.12 and the dependencies recorded in `uv.lock`. From the repository root, install them and open the notebook.

   ```powershell
   uv sync --locked
   uv run --with jupyterlab jupyter lab notebooks/workflow.ipynb
   ```

2. Validate the entire source CSV from the repository root.

   ```powershell
   uv run --no-project python steps/ingestion/validate_csv.py data/raw/dataset-electric.csv
   ```

   The file is comma-delimited and UTF-8 compatible. It contains **145,366 data records** with columns `Datetime` and `PJME_MW`. The validator found four repeated timestamp groups and 30 two-hour gaps. Preserve those records in the raw copy. [Full CSV validation](steps/ingestion/csv_validation.json)

3. Run the notebook cells in order. On a different computer, update the original absolute paths in the CSV-loading cell and the `ARTIFACTS` assignment. The notebook explores demand patterns, prepares `lag24`, `lag168`, and `roll_24`, and compares Ridge regression with a baseline that uses the reading from 24 hours earlier. Keep the training and test sets in chronological order. [Analysis notebook](notebooks/workflow.ipynb)

   | Local experiment | MAE (MW) | RMSE (MW) | R² | MAPE |
   | --- | ---: | ---: | ---: | ---: |
   | 24-hour lag baseline | 2,183.99 | 3,008.93 | 0.78514 | 6.93% |
   | Ridge | 1,837.46 | 2,448.86 | 0.85768 | 5.82% |

   The Azure workflow uses a different feature set. Its results are reported in step 6. [Local metrics CSV](artifacts/model_comparison.csv) · [Demand patterns](artifacts/consumption_over_t_h_d_m.png)

![Chronological training and test periods from the local notebook](artifacts/train_test.png)

## 2. Create the Azure resources and upload the CSV

Install Azure CLI with the `datafactory` and `ml` extensions. The PowerShell examples run from the repository root and use the resource names from the 27 November redeployment. Substitute your own names for a separate environment. [Azure CLI installation](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli)

```powershell
az login --use-device-code
az account set --subscription formation-devops-simplon
az extension add --name datafactory
az extension add --name ml

$sub = az account show --query id -o tsv
$group = 'artiElHabib'
$factory = 'adf-electric-elh-ne-2026'
$storage = 'stelectricelhne2026'
$workspace = 'aml-electricity-elh-ne-2026'
$compute = 'electricity-cpu-1core'
az resource list -g $group --query "[].{Name:name,Type:type,Region:location}" -o table
```

1. Reuse the existing **Resource Group**, **Storage account**, and **Data Factory** when available. For a fresh deployment, create them in **North Europe**. Enable **Hierarchical namespace** under **Storage account → Create → Advanced** to use ADLS Gen2.
2. Under **Storage account → Data storage → Containers**, create `incoming` and `raw` with private access. The first receives the upload. The second stores dated copies for Azure ML.
3. Upload the validated file to `incoming/dataset-electric.csv`. Use a machine with network access to the storage account and a role that permits data uploads. If the destination already exists, verify its contents first.

   ```powershell
   az storage blob upload --account-name $storage --container-name incoming --name dataset-electric.csv --file data/raw/dataset-electric.csv --auth-mode login --overwrite false
   ```

A `403` can come from either network access or data permissions. Check the storage firewall, private endpoint and DNS, then check data-plane roles in **Access control (IAM)**. The project storage account was returned to private network access after setup. [Azure CLI storage data permissions](https://learn.microsoft.com/en-us/azure/storage/blobs/authorize-data-operations-cli)

![Private incoming and raw containers in the original ADLS Gen2 account](steps/ingestion/snapshots/05_private_containers.png)

Other setup screens show [Hierarchical namespace enabled](steps/ingestion/snapshots/04_storage_hns_security.png) and [the uploaded source file](steps/ingestion/snapshots/06_incoming_uploaded.png).

## 3. Copy the file with Azure Data Factory

### Create the linked service, datasets, and pipeline

1. Open the factory and choose **Launch Studio → Manage → Linked services → New**. Pick **Azure Data Lake Storage Gen2**. For recurring runs, use the factory's **System-assigned managed identity** with **Storage Blob Data Reader** on `incoming` and **Storage Blob Data Contributor** on `raw`. For private storage, select an Integration Runtime in an ADF **Managed Virtual Network**, approve its `dfs` and `blob` private endpoints, and select **Test connection**. The 27 November deployment used `ir-adls-private` and temporary container-scoped SAS credentials after role assignment was denied. A fresh run needs valid credentials. [ADF ADLS Gen2 connector](https://learn.microsoft.com/en-us/azure/data-factory/connector-azure-data-lake-storage)
2. In **Author → Datasets**, create both datasets in **Binary** format.

   | Dataset | Container | Directory | File name |
   | --- | --- | --- | --- |
   | `ds_incoming_csv_binary` | `incoming` | Container root | `dataset-electric.csv` |
   | `ds_raw_csv_binary` | `raw` | `2026/11/27` for this run | `dataset-electric.csv` |

3. Create `pl_ingest_electricity_raw`. Add a **Copy Data** activity named `Copy_original_csv`. Select the source and sink datasets and enable **Data consistency verification** in **Settings**. Binary copying preserves the file bytes. The validator in step 1 checks the CSV schema.
4. Choose **Validate → Publish all → Add trigger → Trigger now**. In **Monitor → Pipeline runs**, confirm that the run and activity succeeded. Check the activity details for one file read, one file written, and **Verified** consistency. [Copy Data sink settings](steps/ingestion/snapshots/21_copy_sink.png) · [Publishing succeeded](steps/ingestion/snapshots/25_publish_success.png)

![Azure Data Factory Copy Data configuration from the original setup](steps/ingestion/snapshots/18_pipeline_copy_definition.png)

### Verify the raw copy

Download the destination file from a machine with read access to private storage. Use the location you set in the sink dataset. The validator should return `byte_identical: true`.

```powershell
$rawBlob = '2026/11/27/dataset-electric.csv'
$download = Join-Path $env:TEMP "electricity-raw-$([guid]::NewGuid()).csv"
az storage blob download --account-name $storage --container-name raw --name $rawBlob --file $download --auth-mode login
uv run --no-project python steps/ingestion/validate_csv.py data/raw/dataset-electric.csv --compare $download
```

Run `8d77aa77-7319-4db0-ae77-5b90fd4714fa` copied **4,070,265 bytes** into `raw/2026/11/27/dataset-electric.csv`. The source and destination shared SHA-256 `4EB2B16D42BF07EC41AB55CB842191594CB69452725A6D3C0991658A628FDE84`. The original 24 November run `7b38554b-ebc4-42ff-beab-afd9b6751bd8` independently recorded the same digest. [27 November run in ADF](https://adf.azure.com/en/monitoring/pipelineruns/8d77aa77-7319-4db0-ae77-5b90fd4714fa?factory=%2Fsubscriptions%2F59b3f2eb-caba-469e-afca-cde678d49c24%2FresourceGroups%2FartiElHabib%2Fproviders%2FMicrosoft.DataFactory%2Ffactories%2Fadf-electric-elh-ne-2026) · [24 November run evidence](steps/ingestion/execution_evidence.json) · [Integrity report](steps/ingestion/integrity_validation.json)

![Original ADF activity details showing success and verified data consistency](steps/ingestion/snapshots/29_copy_details_consistency_verified.png)

See [the original run in ADF Monitor](steps/ingestion/snapshots/30_pipeline_run_succeeded.png) and [the destination CSV in ADLS](steps/ingestion/snapshots/31_raw_destination_file.png).

### Restore the pipeline from ARM

1. Extract the [ADF Studio ARM export](steps/datafactory/template/ElectricityConsumption-live-arm.zip). The `factory/` directory defines the factory. The top-level `ARMTemplateForFactory.json` defines the linked service, datasets, and pipeline. Its associated parameters file supplies deployment inputs.
2. Open **Azure Portal → Deploy a custom template → Build your own template in the editor → Load file**. Load the factory definition if the factory is missing and set the region to `northeurope`. Next, load the top-level workload template and set `factoryName` to the target factory.
3. Set `ls_adls_energy_properties_typeProperties_url` to `https://<storage-account>.dfs.core.windows.net`. If reproducing the historical account-key configuration, enter the key only in the secure `ls_adls_energy_accountKey` field. Its value is blank in the export. For Managed Identity, configure the linked service in Studio as above.
4. Review the sink path after import. The ARM export uses `raw/2026/11/24/dataset-electric.csv`. Update the path or apply the parameterized path in step 9. Publish and run one copy before continuing to Azure ML. [Manual ARM deployment for ADF](https://learn.microsoft.com/en-us/azure/data-factory/continuous-integration-delivery-manual-promotion)

The [legacy factory template](steps/datafactory/template/template.json) and [parameter file](steps/datafactory/template/parameters.json) are also included. Review their old East US default and Git settings before using them.

## 4. Configure Azure Machine Learning

Create or reuse a Workspace in **North Europe**, a CPU compute cluster, and a Datastore named `ds_raw_energy_blob` pointed at the `raw` container. The Workspace holds jobs and models. The compute cluster runs the Python stages. The Datastore gives the storage location a stable name.

```powershell
$tpl = 'steps/azureml/template'
$aml = @('--subscription', $sub, '--resource-group', $group, '--workspace-name', $workspace)
az ml workspace show --subscription $sub -g $group -n $workspace --query '{name:name,location:location}'
az ml compute list @aml -o table
az ml datastore show @aml -n ds_raw_energy_blob --query '{name:name,account_name:account_name,container_name:container_name}'
```

Run the corresponding creation commands for any missing resources. Use a unique Workspace name. Update `$workspace` and `$aml` if the name changes.

```powershell
az ml workspace create -f "$tpl/workspace.yml" --subscription $sub -g $group -n $workspace
az ml compute create @aml -f "$tpl/compute.yml"
az ml datastore create @aml -f "$tpl/datastore.yml" --set "account_name=$storage"
```

- `compute.yml` defines `electricity-cpu` on `Standard_DS11_v2`, scaling from zero to one node. Check regional and VM-family quotas. The two-core cluster hit `ClusterCoreQuotaReached` in the recorded deployment, and the training run succeeded on `electricity-cpu-1core` using `Standard_D1_v2`. Set `$compute` to the available cluster you intend to use. [DSv2 quota screenshot](steps/azureml/snapshots/29_dsv2_family_six_used_zero_available.jpg)
- Give the Azure ML job identity access to the `raw` data and check the private network route. A machine submitting templates with local code or downloading outputs also needs access to Workspace storage. [Azure ML data access](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-read-write-data-v2?view=azureml-api-2)

![Azure ML Workspace in North Europe during the original setup](steps/azureml/snapshots/11_workspace_north_europe_succeeded.jpg)

## 5. Register the raw CSV as a Data Asset

Use the path that passed the integrity check. The Datastore already identifies the `raw` container, so the path starts at the date folder.

```powershell
$rawBlob = '2026/11/27/dataset-electric.csv'
$rawUri = "azureml://datastores/ds_raw_energy_blob/paths/$rawBlob"
$dataVersion = '1'
az ml data show @aml -n electricity-consumption-csv -v $dataVersion --query path -o tsv
```

Reuse the Data Asset version if it points to the correct file. Choose a new version when registering a different file and carry that version into training and inference.

```powershell
az ml data create @aml -f "$tpl/data.yml" --version $dataVersion --path $rawUri
$dataAsset = "azureml:electricity-consumption-csv:$dataVersion"
```

![Azure ML preview of the raw CSV showing Datetime and PJME_MW](steps/azureml/snapshots/24_raw_csv_preview_verified.jpg)

The original setup also captured [Azure ML Datastore creation](steps/azureml/snapshots/23_blob_datastore_created_success.jpg).

## 6. Train and evaluate the model

The completed cloud training uses `pipeline.yml` and `src/workflow.py` under `steps/azureml/template/`. Preserve that folder structure so Azure ML can upload the code. [Training template](steps/azureml/template/pipeline.yml) · [Training implementation](steps/azureml/template/src/workflow.py)

```powershell
$dataAsset = "azureml:electricity-consumption-csv:$dataVersion"
$trainArgs = @('--set', "settings.default_compute=azureml:$compute", "inputs.raw_csv.path=$dataAsset")
az ml job validate @aml -f "$tpl/pipeline.yml" @trainArgs
$trainJob = az ml job create @aml -f "$tpl/pipeline.yml" @trainArgs --query name -o tsv
az ml job stream @aml -n $trainJob
az ml job show @aml -n $trainJob --query status -o tsv
az ml job list @aml --parent-job-name $trainJob -o table
```

Wait for **Completed** and check all four child jobs.

| Stage | What it does |
| --- | --- |
| `summarize_data` | Writes descriptive statistics to `summary.csv` and reports missing or invalid values and identical rows in `quality.json`. |
| `prepare_and_split` | Parses the columns, drops invalid values and identical rows, sorts the readings, and builds 13 features. `Lag_1`, `Lag_24`, and `Lag_168` use exact prior timestamps. The chronological split is approximately 80/20 and keeps records at the boundary timestamp together. |
| `train_model` | Fits `Ridge(alpha=0.001)` and writes `model.joblib`. |
| `score_and_evaluate` | Scores the test set and writes `predictions.csv` and `metrics.json`. |

Local verification of the Azure template placed the last training row at `2015-04-11 09:00:00` and the first test row at `2015-04-11 10:00:00`. In Azure ML Studio, open **Jobs → score_and_evaluate → Outputs + logs**. The recorded cloud training run produced the following results on **29,022** test rows.

| Cloud metric | Value |
| --- | ---: |
| MAE | 776.52 MW |
| RMSE | 994.92 MW |
| R² | 0.97651 |

These results measure forecasts made with access to actual earlier readings. [Cloud metrics JSON](steps/redeployment/training_metrics.json) · [Completed cloud training job](https://ml.azure.com/runs/electricity-training-20261127-1core?wsid=%2Fsubscriptions%2F59b3f2eb-caba-469e-afca-cde678d49c24%2Fresourcegroups%2FartiElHabib%2Fworkspaces%2Faml-electricity-elh-ne-2026)

### Reproduce the original Classic Designer draft

In the historical workspace `aml-electricity-ne-v2`, open **Designer → Pipeline drafts → Electricity Forecasting - Training Template → Clone** if the draft is available. Choose a valid compute target before submitting. The old draft referenced the unavailable `ElectricityConsumtionCC`.

To rebuild the graph, start with the Dataset. Add **Summarize Data**, **Clean Missing Data**, **Remove Duplicate Rows**, **Edit Metadata**, and **Execute Python Script** for feature engineering. Follow with **Select Columns in Dataset**, **Split Data**, **Linear Regression** and **Train Model**, then **Score Model** and **Evaluate Model**. Set `PJME_MW` as the label. Set the first output fraction to 0.8, turn off randomization, and verify that the latest training timestamp precedes the earliest test timestamp. The completed training run above uses YAML v2 jobs. [Classic feature script](steps/designer/feature_engineering_classic.py) · [Chronology check](steps/designer/verify_chronology_classic.py) · [Azure ML Designer](https://learn.microsoft.com/en-us/azure/machine-learning/concept-designer?view=azureml-api-2)

![Original Classic Designer training graph](steps/designer/snapshots/10_training_draft_full_graph.jpg)

See [the saved draft](steps/designer/snapshots/42_training_template_visible_in_pipeline_drafts.jpg), [the 80% split with randomization disabled](steps/designer/snapshots/15_split_rows_80_percent_no_randomization.jpg), and [Designer graph validation](steps/designer/snapshots/24_graph_validation_passed.jpg).

## 7. Register the model

Open the successful training run in Azure ML Studio. Select its `train_model` child and register the `model` output. The documented model is `forecasting-model-v1:1`, registered from child job `5639aa9c-849b-45aa-93ea-26f7146e570e` in `electricity-training-20261127-1core`.

For a new run, set `$trainJob` to its parent job name. The commands find the completed training child and register its output under a new model version.

```powershell
$child = az ml job list @aml --parent-job-name $trainJob --query "[?display_name=='train_model' && status=='Completed'].name | [0]" -o tsv
if (-not $child) { throw 'The completed train_model child job was not found.' }
$modelVersion = Read-Host 'New model version'
$modelUri = "azureml://jobs/$child/outputs/model/paths/model.joblib"
az ml model create @aml -n forecasting-model-v1 --version $modelVersion --type custom_model --path $modelUri --tags "source_job=$trainJob" "source_step=$child"
az ml model show @aml -n forecasting-model-v1 --version $modelVersion --query '{name:name,version:version,tags:tags}'
```

The optional SDK check reads the documented training run and model from Azure using the signed-in CLI account. [SDK verification script](steps/azureml/template/verify_azure_assets.py) · [Register models from job outputs](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-models?view=azureml-api-2)

```powershell
uv run --no-project --with azure-ai-ml --with azure-identity python "$tpl/verify_azure_assets.py" --subscription-id $sub --resource-group $group --workspace-name $workspace --job electricity-training-20261127-1core
```

## 8. Run batch inference

Prepare a CSV with a `Datetime` header and the requested timestamps. The model requires measured demand from 1, 24, and 168 hours before each target. The batch uses history from before the earliest requested timestamp. Start with the bundled single-timestamp request. [Sample inference request](steps/azureml/template/inference_example.csv)

The batch template runs `import_and_prepare_features` and then `score_model` using the registered model. It writes a `predictions.csv` with `Datetime` and `Predicted_MW`. The default request is in the template directory. For a CSV already stored in Azure, append an `inputs.request.path` override containing its Azure ML Datastore URI to `$inferArgs`. [Batch inference template](steps/azureml/template/inference.yml) · [Inference implementation](steps/azureml/template/src/inference.py)

```powershell
$modelVersion = '1'
$inferArgs = @('--set', "settings.default_compute=azureml:$compute", "inputs.history.path=$dataAsset", "inputs.forecasting_model.path=azureml:forecasting-model-v1:$modelVersion")
az ml job validate @aml -f "$tpl/inference.yml" @inferArgs
$inferJob = az ml job create @aml -f "$tpl/inference.yml" @inferArgs --query name -o tsv
az ml job stream @aml -n $inferJob
az ml job show @aml -n $inferJob --query status -o tsv
az ml job download @aml -n $inferJob --output-name predictions --download-path ./predictions
```

The Azure job `electricity-inference-20261127` initially queued because the regional core quota was full. A later check showed **Completed** for the job and both child jobs. The original client received `AuthorizationFailure` when downloading the output from private Workspace storage. To inspect the CSV, rerun the download from a machine with private network access and appropriate storage permissions. [Completed batch inference job](https://ml.azure.com/runs/electricity-inference-20261127?wsid=%2Fsubscriptions%2F59b3f2eb-caba-469e-afca-cde678d49c24%2Fresourcegroups%2FartiElHabib%2Fworkspaces%2Faml-electricity-elh-ne-2026)

## 9. Push the templates and automate the workflow

Git stores the templates. ADF performs ingestion and Azure ML executes the jobs. GitHub Actions coordinates the services and submits the training code from the selected commit.

### Parameterize the ADF destination

The published pipeline uses the fixed folder `2026/11/27`. Apply the following changes before running the automation.

1. In **ADF Studio → Author → Datasets → ds_raw_csv_binary**, add a String parameter named `rawFolder`. Under **Connection → File path → Directory**, choose **Add dynamic content** and enter `@dataset().rawFolder`. Keep the container `raw` and the filename `dataset-electric.csv`.
2. In `pl_ingest_electricity_raw`, add a String parameter named `rawFolder`. Under **Copy_original_csv → Sink → Dataset properties**, pass `@pipeline().parameters.rawFolder` into the Dataset parameter.
3. Choose **Validate → Publish all**. Use **Trigger now** with a test folder such as `2026/11/27/manual-check`. Confirm the run succeeded and the file exists. Each automated run uses its own `raw/YYYY/MM/DD/<run-id>-<attempt>/dataset-electric.csv`. [ADF parameters and expressions](https://learn.microsoft.com/en-us/azure/data-factory/how-to-expression-language-functions)

### Set up GitHub authentication and the runner

1. Have the Azure administrator configure a **Microsoft Entra application and service principal** with a **federated credential** for your GitHub repository and the `azure-training` Environment. Grant the identity access to launch and monitor the ADF pipeline and run and read jobs in the Azure ML Workspace. Include model registration permission if you intend to use it. Give the job identities the appropriate permissions on the data. [GitHub OIDC with Azure](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-azure)
2. In **GitHub → Settings → Environments → azure-training**, add `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, and `AZURE_SUBSCRIPTION_ID` as Environment Secrets. Add the following Environment Variables, using the actual Azure names if they differ.

   | Variable | Value from the reported deployment |
   | --- | --- |
   | `AZURE_RESOURCE_GROUP` | `artiElHabib` |
   | `ADF_FACTORY` | `adf-electric-elh-ne-2026` |
   | `AML_WORKSPACE` | `aml-electricity-elh-ne-2026` |
   | `AML_COMPUTE` | `electricity-cpu-1core` |

3. Connect a Linux **self-hosted runner** with the label `azure-private`. Install Azure CLI and the `datafactory` and `ml` extensions. The runner needs network and DNS access to private workspace storage and connectivity to GitHub, Entra, and Azure management APIs. Restrict it to trusted repositories and authorized branches. [GitHub self-hosted runners](https://docs.github.com/en/actions/hosting-your-own-runners/managing-self-hosted-runners/about-self-hosted-runners) · [Azure ML private workspaces](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-secure-workspace-vnet?view=azureml-api-2)

### Push, run manually, and schedule

Review the Git remote and the files you plan to share. Check the deployment details visible in screenshots before sharing the repository outside your organization. Keep credentials and downloaded model files out of Git.

```powershell
New-Item -ItemType Directory -Path .github/workflows -Force | Out-Null
Copy-Item steps/automation/electricity-training.yml .github/workflows/electricity-training.yml

git remote -v
git status --short
git add -- README.md pyproject.toml uv.lock steps .github/workflows/electricity-training.yml
git diff --cached --name-status
git diff --cached --stat
git commit -m "Document and automate Azure electricity forecasting"
git push -u origin HEAD
```

If `git status` shows the deleted starter files `app.py`, `notebooks/EDA.ipynb`, or `src/azure1/__init__.py`, stage those deletions with the cleanup commit. Review any other local notebook and metrics edits before committing them.

1. Merge to the default branch, then open **GitHub → Actions → Electricity ingestion and training → Run workflow**. Start with default options. The workflow waits for ADF to report `Succeeded` before submitting training on the raw file from that run.
2. Verify the ADF run ID and Azure ML job name in the GitHub logs. Confirm **Succeeded** in ADF Monitor and **Completed** in Azure ML Jobs. Review the evaluation metrics.
3. Enable `register_model` during manual dispatch to register a new model version. To also run batch scoring, set `request_uri` to the Datastore URI of an uploaded timestamp CSV. The workflow uses that run's model and raw history.
4. After the manual run passes, add `schedule` under `on` alongside the existing `workflow_dispatch` block. This example runs ingestion and training on Mondays at 05:15 UTC from the default branch. Arrange for the updated history CSV to arrive in `incoming` before the scheduled start. Use the manual dispatch inputs for registration and batch inference.

   ```yaml
     schedule:
       - cron: "15 5 * * 1"
   ```

To pause the schedule, remove that block or disable the workflow from **Actions**. [Automation template](steps/automation/electricity-training.yml) · [Azure ML and GitHub Actions](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-github-actions-machine-learning) · [GitHub Actions scheduling](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

## 10. Template and evidence index

| File or folder | Purpose |
| --- | --- |
| [dataset-electric.csv](data/raw/dataset-electric.csv) · [validate_csv.py](steps/ingestion/validate_csv.py) | Original data and full-file validation. |
| [workflow.ipynb](notebooks/workflow.ipynb) · [artifacts](artifacts/) | Local analysis, baseline, regression, figures, and local metrics. |
| [ADF ARM export](steps/datafactory/template/ElectricityConsumption-live-arm.zip) · [Copy Data JSON](steps/ingestion/pl_ingest_electricity_raw.json) | Restore the Data Factory workload or reuse the Copy Data definition. |
| [workspace.yml](steps/azureml/template/workspace.yml) · [compute.yml](steps/azureml/template/compute.yml) · [datastore.yml](steps/azureml/template/datastore.yml) · [data.yml](steps/azureml/template/data.yml) | Define the Azure ML Workspace, compute cluster, Datastore, and Data Asset. |
| [pipeline.yml](steps/azureml/template/pipeline.yml) · [workflow.py](steps/azureml/template/src/workflow.py) | Run training and evaluation. |
| [inference.yml](steps/azureml/template/inference.yml) · [inference.py](steps/azureml/template/src/inference.py) · [inference_example.csv](steps/azureml/template/inference_example.csv) | Score requested hours using historical readings and a registered model. |
| [Classic feature script](steps/designer/feature_engineering_classic.py) · [Observed Classic script](steps/designer/feature_engineering_observed.py) · [Chronology check](steps/designer/verify_chronology_classic.py) | Rebuild or inspect the Designer draft. |
| [SDK verification](steps/azureml/template/verify_azure_assets.py) · [Azure training metrics](steps/redeployment/training_metrics.json) | Verify the registered model and inspect the documented training results. |
| [electricity-training.yml](steps/automation/electricity-training.yml) | Automate cloud ingestion, training, evaluation, and optional registration and inference. |

A complete run leaves an ADF run ID, a raw file path and checksum, a training run with its metrics, a registered model version, and an inference run with a predictions output. Keep those records together when repeating the project.
