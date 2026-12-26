from typing import List
from venv import logger
from fastapi import APIRouter, Request, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import os
from src.routers.input_router import remove_expired
import httpx
from src.core.limiter import limiter
from src.schemas.db import supabase
from src.services.insert import add_clothes
from postgrest.exceptions import APIError

router = APIRouter()

TEMPLATE_PATH=os.getenv('TEMPLATE_PATH', 'templates')

templates = Jinja2Templates(directory=TEMPLATE_PATH)

# Not "/" since that is the upload page (see main.py)
@router.get("/clothes", response_class=HTMLResponse)
@limiter.limit('3/minute')
def read_clothes(request: Request):
    # Shows every active piece of clothing in the database
    response = supabase.table('clothes').select('*').eq('is_active', True).execute()
    clothes = response.data
    return templates.TemplateResponse(request, 'info.html', {'clothes': clothes})

@router.get('/add', response_class=HTMLResponse)
def add_clothes_form(request: Request):
    return templates.TemplateResponse(request, 'add_clothes.html')

@router.post('/add')
@limiter.limit('3/minute')
async def get_clothes(
    request : Request, # Need this or limiter will not work
    color: str = Form(...),
    category: str = Form(...),
    attributes: List[str] = Form([]),
    image: UploadFile = File(None),
):
    '''
    Stores the clothing (and its image if one was given) using
    services/insert function add_clothes, then redirects to /clothes
    '''
    # The form has a few attribute boxes, so drop the ones left empty
    attributes = [a.strip() for a in attributes if a.strip()]
    
    # Delete clothes if it has expired from database
    remove_expired()

    clothes = {'color': color, 'category': category, 'attributes': attributes}
    file, content = None, None
    if image and image.filename != "":
        file = image.filename
        content = await image.read()

    # Supabase calls block so run them off the event loop
    try:
        result = await run_in_threadpool(add_clothes, content, file, clothes)
        return result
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

