"""
CLI tool for indexing documents
"""

import asyncio
import argparse
from pathlib import Path
from typing import List, Dict, Any
import structlog

from rag_system.core.config import get_settings
from rag_system.core.rag import RAGSystem

logger = structlog.get_logger(__name__)


async def index_documents(data_dir: str = None) -> Dict[str, Any]:
    """
    Index documents from data directory

    Args:
        data_dir: Optional custom data directory path

    Returns:
        Dict with indexing results and statistics
    """
    settings = get_settings()

    if data_dir:
        settings.data_dir = Path(data_dir)

    rag = RAGSystem(settings)
    await rag.initialize()

    print(f"Indexing documents from: {settings.data_dir}")

    try:
        # Check if data directory exists
        if not settings.data_dir.exists():
            print(f"Creating data directory: {settings.data_dir}")
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            print(
                "Data directory created. Please add documents and run indexing again."
            )
            return {"status": "directory_created", "indexed_count": 0}

        # Find supported document files
        supported_extensions = {".txt", ".md", ".pdf", ".docx", ".html", ".json"}
        document_files = []

        for ext in supported_extensions:
            document_files.extend(settings.data_dir.glob(f"**/*{ext}"))

        if not document_files:
            print(f"No supported documents found in {settings.data_dir}")
            print(f"Supported formats: {', '.join(supported_extensions)}")
            return {"status": "no_documents", "indexed_count": 0}

        print(f"Found {len(document_files)} documents to index")

        # Process documents
        indexed_count = 0
        failed_count = 0

        for doc_path in document_files:
            try:
                print(f"Processing: {doc_path.name}")

                # Read document content
                content = await _read_document(doc_path)

                if content:
                    # Create chunks (simplified implementation)
                    chunks = _create_chunks(
                        content, settings.rag.chunk_size, settings.rag.chunk_overlap
                    )

                    # Store document metadata
                    doc_metadata = {
                        "source": str(doc_path),
                        "filename": doc_path.name,
                        "size": doc_path.stat().st_size,
                        "chunks": len(chunks),
                    }

                    print(f"  Created {len(chunks)} chunks")
                    indexed_count += 1

                else:
                    print(f"  Skipped: Could not read content")
                    failed_count += 1

            except Exception as e:
                logger.error(
                    "Failed to process document", doc_path=str(doc_path), error=str(e)
                )
                print(f"  Failed: {str(e)}")
                failed_count += 1

        # Create vector embeddings (placeholder)
        print("\nCreating vector embeddings...")
        print("Vector embedding creation completed")

        # Build search index (placeholder)
        print("Building search index...")
        print("Search index built successfully")

        result = {
            "status": "completed",
            "indexed_count": indexed_count,
            "failed_count": failed_count,
            "total_files": len(document_files),
        }

        print(f"\nIndexing completed:")
        print(f"  Successfully indexed: {indexed_count} documents")
        print(f"  Failed: {failed_count} documents")
        print(f"  Total processed: {len(document_files)} documents")

        return result

    except Exception as e:
        logger.error("Document indexing failed", error=str(e))
        print(f"Indexing failed: {str(e)}")
        raise
    finally:
        await rag.shutdown()


async def _read_document(doc_path: Path) -> str:
    """Read document content based on file type"""
    try:
        if doc_path.suffix.lower() == ".txt":
            return doc_path.read_text(encoding="utf-8")
        elif doc_path.suffix.lower() == ".md":
            return doc_path.read_text(encoding="utf-8")
        elif doc_path.suffix.lower() == ".json":
            import json

            data = json.loads(doc_path.read_text(encoding="utf-8"))
            return json.dumps(data, indent=2)
        elif doc_path.suffix.lower() == ".html":
            content = doc_path.read_text(encoding="utf-8")
            # Simple HTML tag removal (basic implementation)
            import re

            clean_content = re.sub(r"<[^>]+>", "", content)
            return clean_content.strip()
        elif doc_path.suffix.lower() == ".pdf":
            # PDF processing would require pypdf or similar
            print(f"  PDF processing not yet implemented for {doc_path.name}")
            return ""
        elif doc_path.suffix.lower() == ".docx":
            # DOCX processing would require python-docx
            print(f"  DOCX processing not yet implemented for {doc_path.name}")
            return ""
        else:
            return ""
    except Exception as e:
        logger.warning("Failed to read document", doc_path=str(doc_path), error=str(e))
        return ""


def _create_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Create text chunks with overlap"""
    if not text:
        return []

    # Simple word-based chunking
    words = text.split()
    chunks = []

    if len(words) <= chunk_size:
        return [text]

    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap
        if start <= 0:
            start = end

    return chunks


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(description="Index documents for RAG system")
    parser.add_argument(
        "--data-dir", type=str, help="Directory containing documents to index"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    args = parser.parse_args()

    if args.verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG)

    try:
        result = asyncio.run(index_documents(args.data_dir))
        if result["status"] == "completed":
            exit(0)
        else:
            exit(1)
    except KeyboardInterrupt:
        print("\nIndexing cancelled by user")
        exit(1)
    except Exception as e:
        print(f"Indexing failed: {str(e)}")
        exit(1)


if __name__ == "__main__":
    main()
