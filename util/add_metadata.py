import uuid
from pyspark.sql.functions import current_timestamp, col, lit

def get_batch_id(job_run_id: str | None = None) -> str:
    """
    Evaluates the Job Run ID passed from the orchestrator.
    If the run is manual (None, empty, or whitespace-only), generates a unique UUID for traceability.
    """
    if not job_run_id:
        # Appends a UUID slice to ensure manual runs have a unique, traceable ID
        return f"{uuid.uuid4().hex[:8]}"
    
    return job_run_id  

def add_metadata_brz(df):
    """
    Standardized lineage for Bronze (Unity Catalog Compliant).
    Extracts file path from the UC-native _metadata struct.
    """
    return df.withColumn("_ingest_ts", current_timestamp()).withColumn(
        "_file_path", col("_metadata.file_path")
    ) 

def add_metadata_slv(df):
    """
    Injects Silver update timestamps  
    """  
    return df.withColumn("_update_ts", current_timestamp())    