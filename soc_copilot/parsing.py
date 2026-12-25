"""Turn raw HDFS log lines into structured rows with Drain3 templates."""

import csv
import json
import logging
import re

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from soc_copilot import config

log = logging.getLogger(__name__)

HEADER = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+\d+\s+(?P<level>[A-Z]+)\s+"
    r"(?P<component>[^:]+):\s+(?P<content>.*)$"
)
BLOCK_ID = re.compile(r"blk_-?\d+")
COLUMNS = ["BlockId", "Timestamp", "Level", "Component", "EventId", "Content"]


def _new_miner() -> TemplateMiner:
    """A miner with no saved state, so the same log always gets the same IDs."""
    settings = TemplateMinerConfig()
    settings.load(str(config.DRAIN3_CONFIG))
    # drain3 0.9.11 reads this value as a string.
    settings.parameter_extraction_cache_capacity = int(settings.parameter_extraction_cache_capacity)
    return TemplateMiner(config=settings)


def parse_logs() -> None:
    """Write parsed_logs.csv (one row per line) and templates.json."""
    miner = _new_miner()
    read = skipped = 0
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.HDFS_LOG, encoding="utf-8", errors="replace") as source, open(
        config.PARSED_LOGS, "w", newline="", encoding="utf-8"
    ) as target:
        writer = csv.writer(target)
        writer.writerow(COLUMNS)
        for line in source:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            read += 1
            match = HEADER.match(line)
            if not match:
                skipped += 1
                continue
            content = match["content"]
            block = BLOCK_ID.search(content)
            cluster = miner.add_log_message(content)["cluster_id"]
            writer.writerow(
                [
                    block.group(0) if block else "",
                    match["date"] + match["time"],
                    match["level"],
                    match["component"],
                    f"E{cluster}",
                    content,
                ]
            )

    templates = {f"E{c.cluster_id}": c.get_template() for c in miner.drain.clusters}
    with open(config.TEMPLATES, "w", encoding="utf-8") as handle:
        json.dump({"lines_read": read, "lines_skipped": skipped, "templates": templates}, handle, indent=2)
    log.info("Parsed %d lines (%d skipped) into %d templates", read, skipped, len(templates))
