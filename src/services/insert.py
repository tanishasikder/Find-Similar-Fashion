from venv import logger
from fastapi.responses import RedirectResponse
from src.schemas.db import supabase, SUPABASE_BUCKET
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from postgrest.exceptions import APIError
import httpx
import logging
from datetime import datetime, timedelta, timezone

def cloth_filename(clothes : dict, file_name : str):
    # Prefix with the prediction so images are easy to find in the bucket
    return f"{clothes['color']}_{clothes['category']}_{file_name}"

def add_clothes(
    file_content : bytes | None,
    file_name : str | None,
    clothes : dict
):
    if file_content and file_name:
        # Raises if the upload fails so nothing half saved gets inserted
        SUPABASE_BUCKET.upload(cloth_filename(clothes, file_name), file_content)

    supabase.table('clothes').insert({
        'color': clothes['color'],
        'category': clothes['category'],
        'attributes' : clothes['attributes'] # Go on supabase and add this
    }).execute()

    return RedirectResponse("/clothes", status_code=303)

@retry(
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True # Raise the real error after the last try, not a RetryError
)

def remove_expired():
    # Calculating the threshold of expiration. Supabase stores times in UTC
    time = datetime.now(timezone.utc) - timedelta(hours=2)
    # Turning time into the format Supabase wants
    exp = time.isoformat()

    try:
        response = (
            supabase.table('clothes')
            .delete()
            .lt('created_at', exp)
            .execute()
        )
        if not response.data:
            logger.warning(f'Delete matched 0 rows for exp={exp}')

        return response
    except APIError as e:
        # Postgrest/Supabase returned a structured error - bad filter, RLS violation
        logger.error(f'Supabase API Error: {e.message} | code={e.code} | details={e.details}')
        raise
    except httpx.TimeoutException:
        logger.error('Supabase request timed out')
        raise
    except httpx.ConnectError:
        logger.error('Could not reach Supabase - network/DNS issue')
        raise

def get_cloth_link(clothes : dict, file_name: str):
    return SUPABASE_BUCKET.get_public_url(cloth_filename(clothes, file_name))
