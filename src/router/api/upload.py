from fastapi import APIRouter, HTTPException, File, UploadFile, Request, Query
import hashlib
import os
from pathlib import Path

router = APIRouter(
    prefix="/api/upload",
    tags=["Upload Multimedia"],
)

# Định nghĩa đường dẫn upload cho Windows
BASE_DIR = Path(__file__).parent.parent.parent.parent  # Lên 4 cấp từ file hiện tại
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

@router.post("/")
async def upload_file(request: Request, file: UploadFile = File(...)):
    """
    Endpoint to upload a multimedia file with duplicate detection.
    - **file**: The file to be uploaded.
    - **user_id**: The ID of the user uploading the file.
    """
    try:
        # Read file content
        file_content = await file.read()
        
        # Calculate MD5 hash of file content
        file_hash = hashlib.md5(file_content).hexdigest()
        
        # Check if file with same hash already exists
        # Tạo thư mục uploads nếu chưa tồn tại
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        
        # Create filename with hash to avoid duplicates
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"{file_hash}{file_extension}"
        file_location = UPLOAD_DIR / unique_filename
        
        # Create public URL for the file
        public_url = f"/uploads/{unique_filename}"
        
        # Check if file already exists
        if file_location.exists():
            return {
                "filename": file.filename,
                "url": public_url,
                "message": "File already exists (duplicate detected)",
                "hash": file_hash,
                "file_path": str(file_location)  # Thêm để debug
            }
        
        # Save file if it doesn't exist
        with open(file_location, "wb") as buffer:
            buffer.write(file_content)
        
        return {
            "filename": file.filename,
            "url": public_url,
            "message": "File uploaded successfully",
            "hash": file_hash,
            "file_path": str(file_location)  # Thêm để debug
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")

@router.get("/list")
async def list_uploaded_files(
    page: int = Query(1, ge=1, description="Page number"),
    size: int = Query(10, ge=1, le=100, description="Items per page")
):
    """
    Get paginated list of uploaded files.
    - **page**: Page number (starts from 1)
    - **size**: Number of items per page (1-100)
    """
    try:
        if not UPLOAD_DIR.exists():
            return {
                "files": [],
                "total": 0,
                "page": page,
                "size": size,
                "total_pages": 0,
                "upload_directory": str(UPLOAD_DIR)  # Thêm để debug
            }
        
        # Get all files in upload directory
        all_files = []
        for file_path in UPLOAD_DIR.iterdir():
            if file_path.is_file():
                file_stat = file_path.stat()
                all_files.append({
                    "filename": file_path.name,
                    "url": f"/uploads/{file_path.name}",
                    "size": file_stat.st_size,
                    "created_at": file_stat.st_ctime
                })
        
        # Sort by creation time (newest first)
        all_files.sort(key=lambda x: x["created_at"], reverse=True)
        
        # Calculate pagination
        total = len(all_files)
        total_pages = (total + size - 1) // size
        start_idx = (page - 1) * size
        end_idx = start_idx + size
        
        # Get files for current page
        files = all_files[start_idx:end_idx]
        
        return {
            "files": files,
            "total": total,
            "page": page,
            "size": size,
            "total_pages": total_pages,
            "upload_directory": str(UPLOAD_DIR)  # Thêm để debug
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list files: {str(e)}")

# Thêm endpoint để kiểm tra đường dẫn
@router.get("/debug/path")
async def debug_upload_path():
    """Debug endpoint to check upload directory path"""
    return {
        "upload_directory": str(UPLOAD_DIR),
        "exists": UPLOAD_DIR.exists(),
        "absolute_path": str(UPLOAD_DIR.absolute()),
        "base_dir": str(BASE_DIR),
        "current_file": __file__
    }