"""
Advanced Image scraper using Playwright for comprehensive image discovery and download
Includes recursive page crawling, sitemap parsing, and directory brute-forcing
"""
import asyncio
import aiohttp
import aiofiles
from playwright.async_api import async_playwright, Page, Browser
from pathlib import Path
from typing import List, Dict, Set, Optional, Any
from urllib.parse import urljoin, urlparse, urlunsplit
import logging
import ipaddress
from tqdm import tqdm
import time
import hashlib
import re
import socket
import xml.etree.ElementTree as ET
import urllib.robotparser

from face_core.config import SCRAPED_DIR, MAX_IMAGES_PER_SITE, SUPPORTED_IMAGE_FORMATS
from face_core.utils import is_valid_image_file, calculate_image_hash
from face_core.duplicate_detector import duplicate_detector
from face_core.image_provenance import (
    provenance_path,
    read_image_provenance,
    write_image_provenance,
)
from face_core.scraper_safety import (
    HostRequestBudget,
    approved_public_url,
    public_addresses_for_host,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _PinnedHostResolver(aiohttp.abc.AbstractResolver):
    """Resolve only the explicitly approved host to its validated IP address."""

    def __init__(self, hostname: str, address: str):
        self.hostname = hostname.casefold().rstrip(".")
        self.address = address

    async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
        if str(host).casefold().rstrip(".") != self.hostname:
            raise OSError("The crawler resolver only permits the approved hostname.")
        address_family = socket.AF_INET6 if ":" in self.address else socket.AF_INET
        return [{
            "hostname": host,
            "host": self.address,
            "port": port,
            "family": address_family,
            "proto": 0,
            "flags": socket.AI_NUMERICHOST,
        }]

    async def close(self):
        return None


class _PublicHostResolver(aiohttp.abc.AbstractResolver):
    """Resolve approved hosts from their pinned address and other hosts only
    when they resolve to public IP addresses."""

    def __init__(self, pinned: Optional[dict[str, str]] = None):
        self.pinned = {
            str(host).casefold().rstrip("."): address
            for host, address in (pinned or {}).items()
            if host and address
        }

    async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
        normalized = str(host).casefold().rstrip(".")
        if normalized in self.pinned:
            addresses = [self.pinned[normalized]]
        else:
            addresses = await asyncio.to_thread(
                public_addresses_for_host, normalized, port
            )
            if not addresses:
                raise OSError(
                    f"{host} does not resolve to a public address."
                )
        return [
            {
                "hostname": host,
                "host": address,
                "port": port,
                "family": socket.AF_INET6 if ":" in address else socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            }
            for address in addresses
        ]

    async def close(self):
        return None


class AdvancedImageScraper:
    """
    Advanced web scraper for comprehensive image discovery using Playwright
    Features:
    - Recursive page crawling through all site links
    - Sitemap.xml parsing for complete page discovery  
    - Common image directory brute-forcing (/wp-content/uploads/, /images/, etc.)
    - JavaScript-rendered content handling
    - WordPress-specific optimizations
    """
    
    def __init__(self):
        self.downloaded_hashes: Set[str] = set()
        self.visited_pages: Set[str] = set()
        self.discovered_urls: Set[str] = set()
        self.approved_hosts: Set[str] = set()
        self.pinned_host: str = ""
        self.pinned_address: str = ""
        self.robots_parser: Optional[urllib.robotparser.RobotFileParser] = None
        self.request_budget = HostRequestBudget()
        self.session_stats = {
            "pages_visited": 0,
            "pages_discovered": 0,
            "images_found": 0,
            "images_downloaded": 0,
            "duplicates_skipped": 0,
            "directories_scanned": 0,
            "budget_exhausted": 0,
            "errors": 0
        }
        
        # Common image directories to check
        self.common_image_paths = [
            '/wp-content/uploads/',
            '/wp-content/uploads/2024/',
            '/wp-content/uploads/2023/',
            '/wp-content/uploads/2022/',
            '/images/',
            '/img/', 
            '/assets/',
            '/assets/images/',
            '/media/',
            '/uploads/',
            '/files/',
            '/gallery/',
            '/photos/',
            '/pictures/',
            '/content/images/',
            '/static/images/',
            '/themes/images/',
        ]
    
    def is_direct_image_url(self, url: str) -> bool:
        """
        Check if URL is a direct link to an image file
        
        Args:
            url: URL to check
            
        Returns:
            True if URL points directly to an image file
        """
        try:
            parsed = urlparse(url.lower())
            path = parsed.path
            
            # Check for common image file extensions
            image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.svg', '.ico']
            return any(path.endswith(ext) for ext in image_extensions)
        except:
            return False
    
    async def setup_browser(self) -> tuple[Browser, Page]:
        """
        Setup Playwright browser and page with advanced settings
        
        Returns:
            Browser and page instances
        """
        try:
            playwright = await async_playwright().start()
            
            # Launch browser with optimized settings for comprehensive crawling
            launch_args = [
                '--no-sandbox',
                '--disable-dev-shm-usage',
                '--disable-gpu',
                '--disable-extensions',
            ]
            try:
                literal_address = ipaddress.ip_address(self.pinned_host)
            except ValueError:
                literal_address = None
            if self.pinned_host and not literal_address and self.pinned_address:
                launch_args.append(
                    f"--host-resolver-rules=MAP {self.pinned_host} {self.pinned_address}"
                )

            browser = await playwright.chromium.launch(
                headless=True,
                args=launch_args,
            )
            
            # Create context with realistic user agent
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                viewport={"width": 1920, "height": 1080},
                java_script_enabled=True,
                accept_downloads=False,
                ignore_https_errors=False,
                service_workers="block",
            )
            
            # Create page from context
            page = await context.new_page()

            async def guard_request(route):
                url = route.request.url
                if not url.startswith(("http://", "https://")):
                    await route.continue_()
                    return
                is_navigation = route.request.is_navigation_request()
                if is_navigation:
                    allowed, reason = await self._url_is_allowed(url)
                    host = urlparse(url).hostname or ""
                    if allowed and not await self.request_budget.acquire(host):
                        allowed = False
                        reason = "The approved host request budget was exhausted."
                else:
                    # Subresources (scripts, styles, CDN images) must be public
                    # but do not need to be on the approved page host.
                    allowed, reason = await self._public_url_is_allowed(url)
                if allowed:
                    await route.continue_()
                else:
                    logger.debug("Blocked crawler request: %s", reason)
                    await route.abort()

            await page.route("**/*", guard_request)
            
            # Set longer timeout for complex sites
            page.set_default_timeout(60000)
            
            return browser, page
            
        except Exception as e:
            logger.error(f"Error setting up browser: {e}")
            message = str(e)
            if "Executable doesn't exist" in message or "playwright install" in message.lower():
                raise RuntimeError(
                    "The Playwright Chromium browser is not installed. Run "
                    "'python -m playwright install chromium' or rerun the setup script."
                ) from e
            raise

    def _host_in_approved_scope(self, host: str) -> bool:
        normalized = (host or "").casefold().rstrip(".")
        for approved in self.approved_hosts:
            base = approved.casefold().rstrip(".")
            if normalized == base or normalized.endswith("." + base):
                return True
        return False

    async def _url_is_allowed(self, url: str, *, check_robots: bool = True) -> tuple[bool, str]:
        parsed = urlparse(url)
        host = (parsed.hostname or "").casefold().rstrip(".")
        if not self._host_in_approved_scope(host):
            return False, "The URL host was not explicitly approved."
        approved_hosts = self.approved_hosts if host in {
            item.casefold().rstrip(".") for item in self.approved_hosts
        } else {host}
        allowed, reason = await asyncio.to_thread(
            approved_public_url, url, approved_hosts
        )
        if not allowed:
            return allowed, reason
        if check_robots and self.robots_parser is not None:
            if not self.robots_parser.can_fetch("FaceImageCollector", url):
                return False, "robots.txt disallows this URL."
        return True, ""

    async def _public_url_is_allowed(self, url: str) -> tuple[bool, str]:
        """Allow any public HTTP(S) URL (used for images/CDN resources)."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").casefold().rstrip(".")
        if not host:
            return False, "The URL does not contain a hostname."
        return await asyncio.to_thread(approved_public_url, url, {host})

    async def _image_download_url_is_allowed(self, url: str) -> tuple[bool, str]:
        scoped_allowed, scoped_reason = await self._url_is_allowed(url)
        if scoped_allowed:
            return True, ""
        parsed = urlparse(url)
        host = (parsed.hostname or "").casefold().rstrip(".")
        if self._host_in_approved_scope(host):
            # Same-site URLs must still obey robots.txt and the host scope.
            return False, scoped_reason
        # Images or redirects hosted on a CDN/public image host.
        return await self._public_url_is_allowed(url)

    def _pinned_connector(self, **options) -> aiohttp.TCPConnector:
        """Build an aiohttp connector pinned to the approved public address."""
        resolver = None
        if self.pinned_host and self.pinned_address:
            resolver = _PinnedHostResolver(self.pinned_host, self.pinned_address)
        return aiohttp.TCPConnector(resolver=resolver, **options)

    def _public_connector(self, **options) -> aiohttp.TCPConnector:
        """Connector that pins the approved host and accepts public CDN hosts."""
        pinned = {}
        if self.pinned_host and self.pinned_address:
            pinned[self.pinned_host] = self.pinned_address
        return aiohttp.TCPConnector(resolver=_PublicHostResolver(pinned), **options)

    async def _request_is_allowed(self, url: str, *, check_robots: bool = True) -> bool:
        """Validate and consume one paced request from the hostname budget."""
        allowed, _reason = await self._url_is_allowed(url, check_robots=check_robots)
        if not allowed:
            return False
        return await self.request_budget.acquire(urlparse(url).hostname or "")

    async def _download_request_is_allowed(self, url: str) -> bool:
        if await self._request_is_allowed(url, check_robots=True):
            return True
        parsed = urlparse(url)
        host = (parsed.hostname or "").casefold().rstrip(".")
        if self._host_in_approved_scope(host):
            return False
        allowed, _reason = await self._public_url_is_allowed(url)
        if not allowed:
            return False
        return await self.request_budget.acquire(host)

    async def _set_approved_host_and_robots(self, base_url: str) -> tuple[bool, str]:
        host = (urlparse(base_url).hostname or "").casefold().rstrip(".")
        if not host:
            return False, "The URL does not contain a hostname."
        self.approved_hosts = {host}
        self.robots_parser = None
        allowed, reason = await self._url_is_allowed(base_url, check_robots=False)
        if not allowed:
            return False, reason
        parsed = urlparse(base_url)
        addresses = await asyncio.to_thread(
            public_addresses_for_host,
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
        )
        if not addresses:
            return False, "The approved hostname has no public address to pin."
        try:
            ipaddress.ip_address(host)
            self.pinned_host = host
            self.pinned_address = host
        except ValueError:
            ipv4_addresses = [address for address in addresses if ":" not in address]
            if not ipv4_addresses:
                return False, "Secure crawling requires an approved public IPv4 address."
            self.pinned_host = host
            self.pinned_address = ipv4_addresses[0]

        robots_url = urljoin(base_url, "/robots.txt")
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(robots_url)
        timeout = aiohttp.ClientTimeout(total=10)
        redirects_followed = 0
        async with aiohttp.ClientSession(
            connector=self._public_connector(), timeout=timeout
        ) as session:
            while True:
                robots_allowed, reason = await self._url_is_allowed(
                    robots_url, check_robots=False
                )
                if not robots_allowed:
                    return False, reason
                if not await self._request_is_allowed(robots_url, check_robots=False):
                    return False, "The approved host request budget was exhausted."
                async with session.get(robots_url, allow_redirects=False) as response:
                    status = response.status
                    if status in (301, 302, 303, 307, 308):
                        location = response.headers.get("Location") or response.headers.get("location")
                        if not location:
                            return False, "robots.txt redirected without a target URL."
                        redirects_followed += 1
                        if redirects_followed > 4:
                            return False, "robots.txt redirected too many times."
                        robots_url = urljoin(robots_url, location)
                        continue
                    if status == 200:
                        parser.parse((await response.text()).splitlines())
                    elif 400 <= status < 500 and status != 429:
                        # RFC 9309: an unavailable robots.txt (4xx) means the
                        # site does not publish restrictions. Many sites return
                        # 403 from a CDN even though the site itself is public.
                        parser.parse(["User-agent: *", "Allow: /"])
                    elif status == 429 or 500 <= status < 600:
                        return False, (
                            f"robots.txt is temporarily unavailable (HTTP {status}). "
                            "Please try again later."
                        )
                    else:
                        return False, f"robots.txt could not be checked (HTTP {status})."
                    break
        self.robots_parser = parser
        return True, ""
    
    async def discover_all_pages(self, base_url: str, page: Page) -> Set[str]:
        """
        Discover all pages on a website through multiple methods
        
        Args:
            base_url: Base website URL
            page: Playwright page instance
            
        Returns:
            Set of discovered page URLs
        """
        all_pages = set()
        
        try:
            # Method 1: Parse sitemap.xml
            sitemap_pages = await self._discover_from_sitemap(base_url)
            all_pages.update(sitemap_pages)
            logger.info(f"Found {len(sitemap_pages)} pages from sitemap.xml")
            
            # Method 2: Crawl starting from homepage
            crawled_pages = await self._crawl_pages_recursively(base_url, page, max_depth=5)
            all_pages.update(crawled_pages)
            logger.info(f"Found {len(crawled_pages)} pages from crawling")
            
            # Method 3: Common page patterns (WordPress, etc.)
            pattern_pages = await self._discover_common_pages(base_url)
            all_pages.update(pattern_pages)
            logger.info(f"Found {len(pattern_pages)} pages from common patterns")
            
            self.session_stats["pages_discovered"] = len(all_pages)
            logger.info(f"Total unique pages discovered: {len(all_pages)}")
            
            return all_pages
            
        except Exception as e:
            logger.error(f"Error discovering pages: {e}")
            return set()

    async def _discover_from_sitemap(self, base_url: str) -> Set[str]:
        """
        Discover pages from sitemap.xml
        
        Args:
            base_url: Base website URL
            
        Returns:
            Set of URLs from sitemap
        """
        sitemap_urls = set()
        
        try:
            # Common sitemap locations
            sitemap_paths = [
                '/sitemap.xml',
                '/sitemap_index.xml', 
                '/wp-sitemap.xml',
                '/sitemaps.xml',
                '/robots.txt'  # Will parse for sitemap references
            ]
            
            async with aiohttp.ClientSession(connector=self._public_connector()) as session:
                for path in sitemap_paths:
                    try:
                        sitemap_url = urljoin(base_url, path)
                        if not await self._request_is_allowed(sitemap_url):
                            continue
                        async with session.get(sitemap_url, timeout=aiohttp.ClientTimeout(total=30), allow_redirects=False) as response:
                            if response.status == 200:
                                content = await response.text()
                                
                                if path == '/robots.txt':
                                    # Parse robots.txt for sitemap references
                                    sitemap_refs = re.findall(r'Sitemap:\s*(.+)', content, re.IGNORECASE)
                                    for ref in sitemap_refs:
                                        ref_urls = await self._parse_sitemap_xml(ref.strip())
                                        sitemap_urls.update(ref_urls)
                                else:
                                    # Parse XML sitemap
                                    urls = await self._parse_sitemap_xml_content(content)
                                    sitemap_urls.update(urls)
                                    
                    except Exception as e:
                        logger.debug(f"Could not access {path}: {e}")
                        continue
                        
        except Exception as e:
            logger.error(f"Error discovering from sitemap: {e}")
            
        return sitemap_urls

    async def _parse_sitemap_xml_content(self, xml_content: str) -> Set[str]:
        """
        Parse sitemap XML content to extract URLs
        
        Args:
            xml_content: XML content string
            
        Returns:
            Set of URLs
        """
        urls = set()
        
        try:
            root = ET.fromstring(xml_content)
            
            # Handle different namespaces
            namespaces = {
                'sitemap': 'http://www.sitemaps.org/schemas/sitemap/0.9',
                '': 'http://www.sitemaps.org/schemas/sitemap/0.9'
            }
            
            # Look for URL entries
            for url_elem in root.findall('.//url', namespaces) + root.findall('.//url'):
                loc_elem = url_elem.find('loc') or url_elem.find('.//loc', namespaces)
                if loc_elem is not None and loc_elem.text:
                    urls.add(loc_elem.text.strip())
            
            # Handle sitemap index files
            for sitemap_elem in root.findall('.//sitemap', namespaces) + root.findall('.//sitemap'):
                loc_elem = sitemap_elem.find('loc') or sitemap_elem.find('.//loc', namespaces)
                if loc_elem is not None and loc_elem.text:
                    # Recursively parse referenced sitemaps
                    try:
                        sub_urls = await self._parse_sitemap_xml(loc_elem.text.strip())
                        urls.update(sub_urls)
                    except:
                        pass
                        
        except Exception as e:
            logger.error(f"Error parsing sitemap XML: {e}")
            
        return urls

    async def _parse_sitemap_xml(self, sitemap_url: str) -> Set[str]:
        """
        Parse sitemap XML from URL
        
        Args:
            sitemap_url: URL of sitemap
            
        Returns:
            Set of URLs
        """
        try:
            if not await self._request_is_allowed(sitemap_url):
                return set()
            async with aiohttp.ClientSession(connector=self._public_connector()) as session:
                async with session.get(sitemap_url, timeout=aiohttp.ClientTimeout(total=30), allow_redirects=False) as response:
                    if response.status == 200:
                        content = await response.text()
                        return await self._parse_sitemap_xml_content(content)
        except Exception as e:
            logger.debug(f"Error parsing sitemap {sitemap_url}: {e}")
            
        return set()

    async def _crawl_pages_recursively(self, base_url: str, page: Page, max_depth: int = 3) -> Set[str]:
        """
        Recursively crawl website pages to discover all internal links
        
        Args:
            base_url: Base website URL
            page: Playwright page instance
            max_depth: Maximum crawling depth
            
        Returns:
            Set of discovered URLs
        """
        discovered = set()
        to_visit = [(base_url, 0)]  # (url, depth)
        visited = set()
        
        base_host = (urlparse(base_url).hostname or "").casefold().rstrip(".")
        visited_per_host: dict[str, int] = {}
        
        while to_visit and len(discovered) < 2000:  # Limit total pages
            current_url, depth = to_visit.pop(0)
            
            if current_url in visited or depth > max_depth:
                continue
                
            visited.add(current_url)
            discovered.add(current_url)
            
            try:
                logger.info(f"Crawling page (depth {depth}): {current_url}")
                await page.goto(current_url, wait_until="domcontentloaded", timeout=30000)
                
                # Find all links on current page
                links = await page.evaluate("""
                    () => {
                        const links = Array.from(document.querySelectorAll('a[href]'));
                        return links.map(link => link.href);
                    }
                """)
                
                # Filter and add internal links (same host and subdomains)
                for link in links:
                    try:
                        parsed = urlparse(link)
                        if not parsed.hostname:
                            continue
                        link_host = parsed.hostname.casefold().rstrip(".")
                        if not (
                            link_host == base_host
                            or link_host.endswith("." + base_host)
                            or base_host.endswith("." + link_host)
                        ):
                            continue
                        if link in visited:
                            continue
                        # Check if this is a direct image URL
                        if self.is_direct_image_url(link):
                            # Don't crawl image URLs, just add them to discovered for direct download
                            discovered.add(link)
                            continue
                        # Skip non-page file types and fragments
                        path_lower = parsed.path.lower()
                        if any(path_lower.endswith(ext) for ext in [
                            '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.zip', '.rar',
                            '.exe', '.mp3', '.mp4', '.avi', '.mov', '.css', '.js',
                        ]):
                            continue
                        clean_url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, '', ''))
                        visited_per_host[link_host] = visited_per_host.get(link_host, 0)
                        if clean_url not in visited and visited_per_host[link_host] < 2000:
                            visited_per_host[link_host] += 1
                            to_visit.append((clean_url, depth + 1))
                    except Exception:
                        continue
                        
            except Exception as e:
                logger.error(f"Error crawling {current_url}: {e}")
                continue
                
        return discovered

    async def _discover_common_pages(self, base_url: str) -> Set[str]:
        """
        Check for common page patterns (WordPress, etc.)
        
        Args:
            base_url: Base website URL
            
        Returns:
            Set of discovered URLs
        """
        # Do not guess common paths. Discovery follows the approved site's
        # links and sitemap references only.
        return set()

    async def find_images_from_directories(self, base_url: str) -> List[str]:
        """Return no candidates; directory enumeration is disabled."""
        return []

    def _extract_images_from_directory_html(self, html_content: str, base_url: str) -> List[str]:
        """
        Extract image URLs from directory listing HTML
        
        Args:
            html_content: HTML content of directory listing
            base_url: Base URL for resolving relative paths
            
        Returns:
            List of image URLs
        """
        image_urls = []
        
        try:
            # Look for href attributes that point to images
            href_pattern = r'href=["\']([^"\']+\.(?:' + '|'.join(ext.lstrip('.') for ext in SUPPORTED_IMAGE_FORMATS) + r'))["\']'
            matches = re.findall(href_pattern, html_content, re.IGNORECASE)
            
            for match in matches:
                full_url = urljoin(base_url, match)
                if self._is_valid_image_url(full_url):
                    image_urls.append(full_url)
                    
            # Also look for direct image references in text
            img_pattern = r'(?:src|href)=["\']([^"\']*\.(?:' + '|'.join(ext.lstrip('.') for ext in SUPPORTED_IMAGE_FORMATS) + r'))["\']'
            img_matches = re.findall(img_pattern, html_content, re.IGNORECASE)
            
            for match in img_matches:
                full_url = urljoin(base_url, match)
                if self._is_valid_image_url(full_url):
                    image_urls.append(full_url)
                    
        except Exception as e:
            logger.error(f"Error extracting images from directory HTML: {e}")
            
        return image_urls

    async def _scan_wordpress_uploads(self, base_url: str, session: aiohttp.ClientSession) -> List[str]:
        """
        Scan WordPress uploads directory with year/month patterns
        
        Args:
            base_url: Base website URL
            session: aiohttp session
            
        Returns:
            List of discovered image URLs
        """
        images = []
        
        # Common WordPress upload patterns
        years = ['2024', '2023', '2022', '2021', '2020']
        months = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12']
        
        for year in years:
            for month in months:
                try:
                    upload_path = f'/wp-content/uploads/{year}/{month}/'
                    dir_url = urljoin(base_url, upload_path)
                    if not (await self._url_is_allowed(dir_url))[0]:
                        continue
                    
                    async with session.get(dir_url, timeout=aiohttp.ClientTimeout(total=10), allow_redirects=False) as response:
                        if response.status == 200:
                            content = await response.text()
                            month_images = self._extract_images_from_directory_html(content, dir_url)
                            images.extend(month_images)
                            logger.info(f"Found {len(month_images)} images in {upload_path}")
                            
                except Exception as e:
                    logger.debug(f"Could not scan {year}/{month}: {e}")
                    continue
                    
        return images

    def _prioritize_highest_quality_images(self, image_urls: List[str]) -> List[str]:
        """
        Prioritize highest quality images by removing smaller versions of the same image
        
        Args:
            image_urls: List of image URLs
            
        Returns:
            List of highest quality image URLs
        """
        # Group images by base name (without size indicators)
        image_groups = {}
        
        for url in image_urls:
            try:
                # Extract base name by removing size indicators like -300x200, -768x1024, etc.
                parsed = urlparse(url)
                filename = Path(parsed.path).name
                
                # Remove size indicators and scaling suffixes
                base_name = re.sub(r'-(\d+x\d+|\d+w|\d+h|scaled|large|medium|small|thumb|thumbnail)', '', filename)
                base_name = re.sub(r'_(\d+x\d+)', '', base_name)
                
                if base_name not in image_groups:
                    image_groups[base_name] = []
                image_groups[base_name].append(url)
                
            except Exception as e:
                logger.debug(f"Could not process URL {url}: {e}")
                continue
        
        # Select highest quality version from each group
        prioritized_urls = []
        
        for base_name, urls in image_groups.items():
            if len(urls) == 1:
                prioritized_urls.append(urls[0])
            else:
                # Sort by likely quality/size (prefer larger dimensions, scaled versions, originals)
                sorted_urls = sorted(urls, key=lambda x: self._calculate_image_quality_score(x), reverse=True)
                prioritized_urls.append(sorted_urls[0])  # Take highest quality
                
                logger.debug(f"Selected {sorted_urls[0]} from {len(urls)} versions of {base_name}")
        
        logger.info(f"Quality filtering: {len(image_urls)} -> {len(prioritized_urls)} images")
        return prioritized_urls
    
    def _calculate_image_quality_score(self, url: str) -> int:
        """
        Calculate quality score for an image URL to prioritize higher quality versions
        
        Args:
            url: Image URL
            
        Returns:
            Quality score (higher is better)
        """
        score = 0
        url_lower = url.lower()
        
        # Prefer scaled/original versions
        if 'scaled' in url_lower:
            score += 1000
        if 'original' in url_lower:
            score += 900
        if 'large' in url_lower:
            score += 800
        if 'full' in url_lower:
            score += 700
        
        # Penalize small versions
        if any(size in url_lower for size in ['thumb', 'thumbnail', 'small', 'icon']):
            score -= 500
        if any(size in url_lower for size in ['66x66', '150x150', '200x']):
            score -= 300
        
        # Extract dimensions and add to score
        dimension_matches = re.findall(r'(\d+)x(\d+)', url)
        if dimension_matches:
            # Take the largest dimension pair found
            max_area = 0
            for width_str, height_str in dimension_matches:
                try:
                    width, height = int(width_str), int(height_str)
                    area = width * height
                    if area > max_area:
                        max_area = area
                except:
                    continue
            score += max_area // 1000  # Convert to reasonable score range
            
        return score
        
    async def find_highest_quality_images(self, page: Page, base_url: str) -> List[str]:
        """
        Find highest quality image URLs by prioritizing resolution and format
        
        Args:
            page: Playwright page instance
            base_url: Base URL for resolving relative URLs
            
        Returns:
            List of high-quality image URLs
        """
        try:
            # Enhanced JavaScript for quality detection
            image_data = await page.evaluate("""
                () => {
                    const images = [];
                    
                    // Helper to estimate quality score
                    const getQualityScore = (url, width, height, source) => {
                        let score = 0;
                        
                        // Prefer larger dimensions
                        score += (width || 0) * (height || 0) / 1000;
                        
                        // Prefer original/full-size indicators in URL
                        if (url.includes('original') || url.includes('full') || url.includes('large')) score += 100;
                        if (url.includes('2x') || url.includes('3x')) score += 50;
                        if (url.includes('1920') || url.includes('1080') || url.includes('2048')) score += 75;
                        
                        // Prefer better formats
                        if (url.includes('.webp')) score += 10;
                        if (url.includes('.png')) score += 5;
                        
                        // Source type priority
                        if (source.includes('picture')) score += 30;
                        if (source.includes('srcset')) score += 20;
                        if (source.includes('original')) score += 25;
                        
                        return score;
                    };
                    
                    // Method 1: Standard img tags with quality analysis
                    document.querySelectorAll('img').forEach(img => {
                        const addImageWithQuality = (url, source) => {
                            if (url && !url.startsWith('data:')) {
                                const width = img.naturalWidth || img.width || 0;
                                const height = img.naturalHeight || img.height || 0;
                                const quality = getQualityScore(url, width, height, source);
                                
                                images.push({
                                    url: url,
                                    width: width,
                                    height: height,
                                    quality: quality,
                                    source: source
                                });
                            }
                        };
                        
                        // Primary sources
                        if (img.src) addImageWithQuality(img.src, 'img-src');
                        if (img.dataset.src) addImageWithQuality(img.dataset.src, 'lazy-src');
                        if (img.dataset.original) addImageWithQuality(img.dataset.original, 'original');
                        if (img.dataset.fullSrc) addImageWithQuality(img.dataset.fullSrc, 'full-src');
                        
                        // Srcset - extract highest quality versions
                        if (img.srcset) {
                            img.srcset.split(',').forEach(entry => {
                                const parts = entry.trim().split(/\\s+/);
                                const url = parts[0];
                                const descriptor = parts[1] || '1x';
                                
                                let quality = getQualityScore(url, 0, 0, `srcset-${descriptor}`);
                                
                                // Boost quality based on descriptor
                                if (descriptor.endsWith('x')) {
                                    quality += parseFloat(descriptor.slice(0, -1)) * 25;
                                } else if (descriptor.endsWith('w')) {
                                    const width = parseInt(descriptor.slice(0, -1));
                                    quality += width / 10; // Higher resolution = higher quality
                                }
                                
                                images.push({
                                    url: url,
                                    width: descriptor.endsWith('w') ? parseInt(descriptor.slice(0, -1)) : 0,
                                    height: 0,
                                    quality: quality,
                                    source: `srcset-${descriptor}`
                                });
                            });
                        }
                    });
                    
                    // Method 2: Picture elements (usually high quality)
                    document.querySelectorAll('picture source').forEach(source => {
                        if (source.srcset) {
                            source.srcset.split(',').forEach(entry => {
                                const parts = entry.trim().split(/\\s+/);
                                const url = parts[0];
                                const descriptor = parts[1] || '1x';
                                
                                let quality = getQualityScore(url, 0, 0, `picture-${descriptor}`) + 30; // Picture elements are generally higher quality
                                
                                if (descriptor.endsWith('w')) {
                                    quality += parseInt(descriptor.slice(0, -1)) / 10;
                                }
                                
                                images.push({
                                    url: url,
                                    width: descriptor.endsWith('w') ? parseInt(descriptor.slice(0, -1)) : 0,
                                    height: 0,
                                    quality: quality,
                                    source: `picture-${descriptor}`
                                });
                            });
                        }
                    });
                    
                    // Method 3: Look for WordPress attachment URLs (usually full size)
                    document.querySelectorAll('a[href*="wp-content/uploads"]').forEach(link => {
                        if (link.href && (link.href.endsWith('.jpg') || link.href.endsWith('.jpeg') || link.href.endsWith('.png') || link.href.endsWith('.webp'))) {
                            images.push({
                                url: link.href,
                                width: 0,
                                height: 0,
                                quality: getQualityScore(link.href, 0, 0, 'wp-attachment') + 40, // WordPress attachments often full-size
                                source: 'wp-attachment'
                            });
                        }
                    });

                    // Method 4: Direct links to full-size image files
                    document.querySelectorAll('a[href]').forEach(link => {
                        try {
                            const href = link.href;
                            if (href && /\\.(jpe?g|png|webp|gif|bmp|tiff?)(\\?.*)?$/i.test(href)) {
                                images.push({
                                    url: href,
                                    width: 0,
                                    height: 0,
                                    quality: getQualityScore(href, 0, 0, 'link-image') + 40,
                                    source: 'link-image'
                                });
                            }
                        } catch (e) {}
                    });
                    
                    return images;
                }
            """)
            
            # Sort by quality and remove duplicates
            seen_urls = set()
            quality_urls = []
            
            # Sort by quality score (highest first)
            image_data.sort(key=lambda x: x['quality'], reverse=True)
            
            for img in image_data:
                url = img['url']
                if url in seen_urls:
                    continue
                    
                try:
                    full_url = urljoin(base_url, url)
                    if self._is_valid_image_url(full_url):
                        quality_urls.append(full_url)
                        seen_urls.add(url)
                except:
                    continue
            
            logger.info(f"Found {len(quality_urls)} quality-optimized images on page")
            return quality_urls
            
        except Exception as e:
            logger.error(f"Error finding high-quality images: {e}")
            return []

    async def find_image_urls(self, page: Page, base_url: str) -> List[str]:
        """
        Find all image URLs on a page using enhanced detection
        
        Args:
            page: Playwright page instance
            base_url: Base URL for resolving relative URLs
            
        Returns:
            List of image URLs
        """
        try:
            # Wait for page to load completely
            await page.wait_for_load_state("networkidle", timeout=30000)
            
            # Enhanced image detection with JavaScript
            image_urls = await page.evaluate("""
                () => {
                    const images = [];
                    
                    // Method 1: Standard img tags
                    document.querySelectorAll('img').forEach(img => {
                        if (img.src) images.push(img.src);
                        if (img.dataset.src) images.push(img.dataset.src); // Lazy loading
                        if (img.dataset.original) images.push(img.dataset.original); // Some lazy loading libraries
                        
                        // Parse srcset
                        if (img.srcset) {
                            const srcsetUrls = img.srcset.split(',').map(entry => {
                                return entry.trim().split(' ')[0];
                            });
                            images.push(...srcsetUrls);
                        }
                    });
                    
                    // Method 2: CSS background images
                    document.querySelectorAll('*').forEach(el => {
                        const style = window.getComputedStyle(el);
                        const bgImage = style.backgroundImage;
                        if (bgImage && bgImage !== 'none') {
                            const matches = bgImage.match(/url\\s*\\(['"]?([^'")]+)['"]?\\)/g);
                            if (matches) {
                                matches.forEach(match => {
                                    const url = match.match(/url\\s*\\(['"]?([^'")]+)['"]?\\)/)[1];
                                    images.push(url);
                                });
                            }
                        }
                    });
                    
                    // Method 3: Picture sources
                    document.querySelectorAll('picture source').forEach(source => {
                        if (source.srcset) {
                            const srcsetUrls = source.srcset.split(',').map(entry => {
                                return entry.trim().split(' ')[0];
                            });
                            images.push(...srcsetUrls);
                        }
                    });
                    
                    // Method 4: Data attributes and custom attributes
                    document.querySelectorAll('[data-bg], [data-background], [data-image]').forEach(el => {
                        if (el.dataset.bg) images.push(el.dataset.bg);
                        if (el.dataset.background) images.push(el.dataset.background);
                        if (el.dataset.image) images.push(el.dataset.image);
                    });
                    
                    return [...new Set(images)]; // Remove duplicates
                }
            """)
            
            # Resolve relative URLs and filter valid images
            resolved_urls = []
            for url in image_urls:
                try:
                    if url.startswith('data:'):
                        continue  # Skip data URLs
                    
                    full_url = urljoin(base_url, url)
                    if self._is_valid_image_url(full_url):
                        resolved_urls.append(full_url)
                except:
                    continue
            
            # Prioritize highest quality versions
            high_quality_urls = self._prioritize_highest_quality_images(resolved_urls)
            
            logger.info(f"Found {len(high_quality_urls)} high-quality image URLs on page (from {len(resolved_urls)} total)")
            return high_quality_urls
            
        except Exception as e:
            logger.error(f"Error finding image URLs: {e}")
            return []
        """
        Find all image URLs on a page
        
        Args:
            page: Playwright page instance
            base_url: Base URL for resolving relative URLs
            
        Returns:
            List of image URLs
        """
        try:
            # Wait for page to load
            await page.wait_for_load_state("networkidle", timeout=30000)
            
            # Find all img tags
            img_elements = await page.query_selector_all('img')
            
            image_urls = []
            for img in img_elements:
                src = await img.get_attribute('src')
                data_src = await img.get_attribute('data-src')  # Lazy loading
                srcset = await img.get_attribute('srcset')
                
                # Try different attributes
                url = src or data_src
                if url:
                    # Resolve relative URLs
                    full_url = urljoin(base_url, url)
                    
                    # Check if it's a valid image URL
                    if self._is_valid_image_url(full_url):
                        image_urls.append(full_url)
                
                # Handle srcset for high-resolution images
                if srcset:
                    srcset_urls = self._parse_srcset(srcset, base_url)
                    image_urls.extend(srcset_urls)
            
            # Find images in CSS backgrounds
            css_images = await self._find_css_background_images(page, base_url)
            image_urls.extend(css_images)
            
            # Remove duplicates
            unique_urls = list(set(image_urls))
            
            logger.info(f"Found {len(unique_urls)} unique image URLs on page")
            return unique_urls
            
        except Exception as e:
            logger.error(f"Error finding image URLs: {e}")
            return []
    
    async def _find_css_background_images(self, page: Page, base_url: str) -> List[str]:
        """
        Find images in CSS background-image properties
        
        Args:
            page: Playwright page instance
            base_url: Base URL for resolving relative URLs
            
        Returns:
            List of background image URLs
        """
        try:
            # Execute JavaScript to find background images
            bg_images = await page.evaluate("""
                () => {
                    const elements = document.querySelectorAll('*');
                    const bgImages = [];
                    
                    elements.forEach(el => {
                        const style = window.getComputedStyle(el);
                        const bgImage = style.backgroundImage;
                        
                        if (bgImage && bgImage !== 'none') {
                            const matches = bgImage.match(/url\\s*\\(['"]?([^'")]+)['"]?\\)/g);
                            if (matches) {
                                matches.forEach(match => {
                                    const url = match.match(/url\\s*\\(['"]?([^'")]+)['"]?\\)/)[1];
                                    bgImages.push(url);
                                });
                            }
                        }
                    });
                    
                    return bgImages;
                }
            """)
            
            # Resolve relative URLs
            resolved_urls = []
            for url in bg_images:
                full_url = urljoin(base_url, url)
                if self._is_valid_image_url(full_url):
                    resolved_urls.append(full_url)
            
            return resolved_urls
            
        except Exception as e:
            logger.error(f"Error finding CSS background images: {e}")
            return []
    
    def _parse_srcset(self, srcset: str, base_url: str) -> List[str]:
        """
        Parse srcset attribute to extract image URLs
        
        Args:
            srcset: srcset attribute value
            base_url: Base URL for resolving relative URLs
            
        Returns:
            List of image URLs from srcset
        """
        urls = []
        try:
            # Parse srcset format: "url1 1x, url2 2x, url3 1024w"
            entries = srcset.split(',')
            for entry in entries:
                parts = entry.strip().split()
                if parts:
                    url = parts[0]
                    full_url = urljoin(base_url, url)
                    if self._is_valid_image_url(full_url):
                        urls.append(full_url)
        except Exception as e:
            logger.error(f"Error parsing srcset: {e}")
        
        return urls
    
    def _is_valid_image_url(self, url: str) -> bool:
        """
        Check if URL points to a valid image
        
        Args:
            url: URL to check
            
        Returns:
            True if valid image URL, False otherwise
        """
        try:
            parsed = urlparse(url)
            if not parsed.netloc:
                return False
            
            path_lower = parsed.path.lower()
            if any(path_lower.endswith(ext) for ext in SUPPORTED_IMAGE_FORMATS):
                return True
            # Many galleries/CDNs serve images without a file extension
            # (e.g. /image/123?format=jpg or signed URLs). The download step
            # validates the actual content, so allow extensionless paths.
            last_segment = path_lower.rsplit("/", 1)[-1]
            return "." not in last_segment
            
        except Exception:
            return False
    
    async def download_image(
        self,
        session: aiohttp.ClientSession,
        url: str,
        output_dir: Path,
        _attempt: int = 0,
        *,
        authorization_confirmed: bool = False,
    ) -> bool:
        """
        Download a single image with exact original quality preservation.

        Redirects are followed manually after validating each target (robots
        and public-address checks stay active), and URLs without a file
        extension get an extension from the response Content-Type.
        """
        source_url = url
        if not authorization_confirmed:
            logger.warning("Refused web image download without authorization confirmation")
            return False
        try:
            parsed = urlparse(source_url)
            raw_name = Path(parsed.path).name
            if not raw_name:
                raw_name = f"image_{hashlib.md5(source_url.encode()).hexdigest()[:8]}"
            extension = Path(raw_name).suffix.lower()
            stem = raw_name[: -len(extension)] if extension else raw_name
            if not stem:
                stem = f"image_{hashlib.md5(source_url.encode()).hexdigest()[:8]}"

            content_type_extensions = {
                "image/jpeg": ".jpg",
                "image/jpg": ".jpg",
                "image/png": ".png",
                "image/webp": ".webp",
                "image/gif": ".gif",
                "image/bmp": ".bmp",
                "image/tiff": ".tiff",
            }
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8',
                'Accept-Encoding': 'gzip, deflate, br',
                'Accept-Language': 'en-US,en;q=0.9',
                'Connection': 'keep-alive',
                'Referer': source_url,
            }

            current_url = source_url
            redirects = 0
            while True:
                if not await self._download_request_is_allowed(current_url):
                    return False
                async with session.get(
                    current_url,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30),
                    allow_redirects=False,
                ) as response:
                    status = response.status
                    if status in (301, 302, 303, 307, 308):
                        location = response.headers.get("Location") or response.headers.get("location")
                        redirects += 1
                        if not location or redirects > 5:
                            logger.debug(f"Too many or invalid redirects for {current_url}")
                            return False
                        next_url = urljoin(current_url, location)
                        if not next_url.startswith(("http://", "https://")):
                            return False
                        current_url = next_url
                        continue

                    if status in (408, 429, 500, 502, 503, 504) and _attempt < 2:
                        retry_after = response.headers.get("Retry-After", "")
                        response.release()
                        try:
                            delay = min(5.0, max(0.5, float(retry_after)))
                        except (TypeError, ValueError):
                            delay = 0.5 * (2 ** _attempt)
                        await asyncio.sleep(delay)
                        return await self.download_image(
                            session,
                            source_url,
                            output_dir,
                            _attempt + 1,
                            authorization_confirmed=authorization_confirmed,
                        )

                    if status != 200:
                        logger.debug(f"HTTP {status} for {current_url}")
                        return False

                    content = await response.read()
                    if len(content) < 256:
                        logger.debug(f"Image too small ({len(content)} bytes): {current_url}")
                        return False

                    content_type = (
                        (response.headers.get("Content-Type") or "")
                        .split(";")[0]
                        .strip()
                        .lower()
                    )
                    if content_type.startswith("text/") or content_type in (
                        "application/json", "application/xml", "application/javascript",
                    ):
                        logger.debug(f"Not an image ({content_type}): {current_url}")
                        return False

                    if extension in SUPPORTED_IMAGE_FORMATS:
                        filename = raw_name
                    else:
                        guessed_extension = content_type_extensions.get(content_type, ".jpg")
                        filename = f"{stem}{guessed_extension}"

                    output_path = output_dir / filename
                    if output_path.exists():
                        same_source = False
                        try:
                            previous = read_image_provenance(output_path)
                            same_source = previous.get("source_url") in (source_url, current_url)
                        except Exception:
                            same_source = False
                        if same_source:
                            return False
                        short_hash = hashlib.md5(source_url.encode()).hexdigest()[:8]
                        output_path = output_dir / (
                            f"{Path(filename).stem}_{short_hash}{Path(filename).suffix}"
                        )
                        if output_path.exists():
                            return False

                    content_hash = hashlib.md5(content).hexdigest()
                    if content_hash in self.downloaded_hashes:
                        self.session_stats["duplicates_skipped"] += 1
                        return False

                    try:
                        async with aiofiles.open(output_path, 'wb') as f:
                            await f.write(content)
                        if not output_path.exists() or output_path.stat().st_size != len(content):
                            logger.error(f"File write verification failed for {current_url}")
                            return False
                        if not self._quick_image_validation(output_path):
                            logger.debug(f"Image validation failed: {current_url}")
                            output_path.unlink(missing_ok=True)
                            return False
                        try:
                            write_image_provenance(
                                output_path,
                                source_url=source_url,
                                authorization_confirmed=authorization_confirmed,
                            )
                        except OSError as provenance_error:
                            logger.error(
                                "Could not record image provenance for %s: %s",
                                current_url,
                                provenance_error,
                            )
                            output_path.unlink(missing_ok=True)
                            return False
                        if duplicate_detector.is_duplicate(output_path):
                            output_path.unlink(missing_ok=True)
                            provenance_path(output_path).unlink(missing_ok=True)
                            self.session_stats["duplicates_skipped"] += 1
                            return False
                        duplicate_detector.add_file_hash(output_path)
                        self.downloaded_hashes.add(content_hash)
                        self.session_stats["images_downloaded"] += 1
                        logger.debug(f"Successfully downloaded: {output_path.name} ({len(content)} bytes)")
                        return True
                    except Exception as write_error:
                        logger.error(f"Error writing file {output_path}: {write_error}")
                        output_path.unlink(missing_ok=True)
                        return False

        except Exception as e:
            logger.error(f"Error downloading image {url}: {e}")
            self.session_stats["errors"] += 1
            return False

    def _quick_image_validation(self, file_path: Path) -> bool:
        """
        Quick validation that a file is likely a valid image without loading it
        
        Args:
            file_path: Path to image file
            
        Returns:
            True if likely valid image, False otherwise
        """
        try:
            # Check file size
            if file_path.stat().st_size < 100:  # Too small
                return False
            
            # Check magic bytes for common image formats
            with open(file_path, 'rb') as f:
                header = f.read(12)
            
            # JPEG magic bytes
            if header[:3] == b'\xff\xd8\xff':
                return True
            
            # PNG magic bytes
            if header[:8] == b'\x89\x50\x4e\x47\x0d\x0a\x1a\x0a':
                return True
            
            # GIF magic bytes
            if header[:6] in (b'GIF87a', b'GIF89a'):
                return True
            
            # WebP magic bytes
            if header[:4] == b'RIFF' and header[8:12] == b'WEBP':
                return True
            
            # BMP magic bytes
            if header[:2] == b'BM':
                return True
            
            # TIFF magic bytes
            if header[:4] in (b'II*\x00', b'MM\x00*'):
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error validating image {file_path}: {e}")
            return False
    
    async def scrape_website(
        self,
        url: str,
        max_images: int = MAX_IMAGES_PER_SITE,
        *,
        _reset_budget: bool = True,
        authorization_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """
        Comprehensive website scraping with advanced image discovery
        
        Args:
            url: Website URL to scrape
            max_images: Maximum number of images (0 = unlimited)
            
        Returns:
            Scraping results
        """
        try:
            if not authorization_confirmed:
                return {
                    "success": False,
                    "url": url,
                    "error": "Confirm authorization before collecting images.",
                    "images_downloaded": 0,
                }
            if _reset_budget:
                self.request_budget.reset()
            safe, reason = await self._set_approved_host_and_robots(url)
            if not safe:
                return {"success": False, "url": url, "error": reason, "images_downloaded": 0}
            if max_images is None:
                max_images = MAX_IMAGES_PER_SITE
            try:
                max_images = int(max_images)
            except (TypeError, ValueError):
                max_images = MAX_IMAGES_PER_SITE
            if max_images < 0:
                max_images = 0
            # max_images == 0 means "download all discovered images".

            # Create output directory
            domain = urlparse(url).netloc.replace('.', '_')
            output_dir = SCRAPED_DIR / domain
            output_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Starting comprehensive scraping of {url}")

            # Direct image URL: no browser/page discovery needed.
            if self.is_direct_image_url(url):
                connector = self._public_connector(limit=1, limit_per_host=1)
                timeout = aiohttp.ClientTimeout(total=120)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    downloaded = await self.download_image(
                        session,
                        url,
                        output_dir,
                        authorization_confirmed=authorization_confirmed,
                    )
                self.session_stats["images_found"] = 1
                result = {
                    "success": True,
                    "url": url,
                    "output_directory": str(output_dir),
                    "pages_discovered": 1,
                    "pages_crawled": 0,
                    "images_found": 1,
                    "images_selected": 1,
                    "images_downloaded": 1 if downloaded else 0,
                    "stats": self.session_stats.copy(),
                }
                if not downloaded and not self.session_stats["duplicates_skipped"]:
                    result["success"] = False
                    result["error"] = (
                        "The image could not be downloaded. Check that the URL is "
                        "public, allowed by robots.txt and points to a supported image."
                    )
                return result
            
            # Setup browser
            browser, page = await self.setup_browser()
            
            try:
                # Phase 1: Discover all pages on the website
                logger.info("Phase 1: Discovering all pages...")
                all_pages = await self.discover_all_pages(url, page)
                logger.info(f"Discovered {len(all_pages)} total pages")
                
                # Phase 2: Directory probing is disabled; only linked pages
                # and sitemap entries are used.
                directory_images = []
                
                # Phase 3: Crawl all discovered pages for images
                logger.info("Phase 3: Extracting images from all pages...")
                all_image_urls = set(directory_images)
                
                # Crawl every discovered page (bounded by the request budget).
                ordered_pages = sorted(
                    all_pages,
                    key=lambda item: (
                        0 if item.rstrip("/") == url.rstrip("/") else 1,
                        item,
                    ),
                )
                pages_to_crawl = []
                for page_url in ordered_pages:
                    if (await self._url_is_allowed(page_url))[0]:
                        pages_to_crawl.append(page_url)
                
                for i, page_url in enumerate(pages_to_crawl):
                    try:
                        if page_url in self.visited_pages:
                            continue

                        page_host = urlparse(page_url).hostname or ""
                        if self.request_budget.remaining(page_host) <= 0:
                            logger.warning(
                                "Request budget exhausted; stopping page crawl at %s", page_url
                            )
                            self.session_stats["budget_exhausted"] = 1
                            break
                            
                        # Check if this is a direct image URL
                        if self.is_direct_image_url(page_url):
                            logger.info(f"Found direct image URL {i+1}/{len(pages_to_crawl)}: {page_url}")
                            all_image_urls.add(page_url)
                            continue
                            
                        logger.info(f"Crawling page {i+1}/{len(pages_to_crawl)}: {page_url}")
                        await page.goto(page_url, wait_until="domcontentloaded", timeout=30000)
                        
                        # Find images on this page with quality prioritization
                        page_images = await self.find_highest_quality_images(page, page_url)
                        if not page_images:
                            # Fallback to standard method if quality detection fails
                            page_images = await self.find_image_urls(page, page_url)
                        all_image_urls.update(page_images)
                        
                        self.visited_pages.add(page_url)
                        self.session_stats["pages_visited"] += 1
                        
                        # Small delay between pages (guard also paces requests)
                        await asyncio.sleep(0.2)
                        
                    except Exception as e:
                        logger.error(f"Error crawling page {page_url}: {e}")
                        self.session_stats["errors"] += 1
                        continue
                
                # Convert to list and update stats. Same-site URLs must obey
                # robots.txt; CDN/external image hosts are checked as public.
                image_urls = []
                for image_url in sorted(all_image_urls):
                    allowed, _reason = await self._image_download_url_is_allowed(image_url)
                    if allowed:
                        image_urls.append(image_url)
                total_found = len(image_urls)
                self.session_stats["images_found"] = total_found
                
                logger.info(f"Total unique images discovered: {total_found}")
                
                # Phase 4: Apply image limit only when a limit is configured
                # (0 = download all discovered images).
                if max_images > 0 and total_found > max_images:
                    image_urls = image_urls[:max_images]
                    logger.info(f"Limiting to {max_images} images from {total_found} found")
                else:
                    logger.info(f"Downloading all {total_found} images found")
                
                # Phase 5: Download all discovered images with duplicate detection
                logger.info("Phase 5: Downloading images...")
                connector = self._public_connector(limit=2, limit_per_host=2)
                timeout = aiohttp.ClientTimeout(total=300)
                
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    # Create download tasks
                    tasks = []
                    for img_url in image_urls:
                        task = self.download_image(
                            session,
                            img_url,
                            output_dir,
                            authorization_confirmed=authorization_confirmed,
                        )
                        tasks.append(task)
                    
                    # Execute downloads with progress tracking
                    successful_downloads = 0
                    for i, task in enumerate(asyncio.as_completed(tasks)):
                        try:
                            success = await task
                            if success:
                                successful_downloads += 1
                            
                            # Update progress every 25 downloads
                            if (i + 1) % 25 == 0:
                                logger.info(f"Downloaded {successful_downloads}/{i+1} images")
                                
                        except Exception as e:
                            logger.error(f"Download task failed: {e}")
                            self.session_stats["errors"] += 1
                
                logger.info(f"Scraping complete! Downloaded {successful_downloads} images")
                
                return {
                    "success": True,
                    "url": url,
                    "output_directory": str(output_dir),
                    "pages_discovered": len(all_pages),
                    "pages_crawled": len(self.visited_pages),
                    "images_found": total_found,
                    "images_selected": len(image_urls),
                    "images_downloaded": successful_downloads,
                    "stats": self.session_stats.copy()
                }
                
            finally:
                await browser.close()
                
        except Exception as e:
            logger.error(f"Error scraping website {url}: {e}")
            return {
                "success": False,
                "url": url,
                "error": str(e),
                "stats": self.session_stats.copy()
            }
    
    async def scrape_multiple_websites(
        self,
        urls: List[str],
        max_images_per_site: int = MAX_IMAGES_PER_SITE,
        *,
        authorization_confirmed: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Scrape images from multiple websites
        
        Args:
            urls: List of website URLs
            max_images_per_site: Maximum images per website
            
        Returns:
            List of scraping results
        """
        results = []
        if max_images_per_site is None:
            max_images_per_site = MAX_IMAGES_PER_SITE
        try:
            max_images_per_site = int(max_images_per_site)
        except (TypeError, ValueError):
            max_images_per_site = MAX_IMAGES_PER_SITE
        if max_images_per_site < 0:
            max_images_per_site = 0
        # 0 = no image-count limit for each host (request budget still applies).
        if not authorization_confirmed:
            return [
                {
                    "success": False,
                    "url": url,
                    "error": "Confirm authorization before collecting images.",
                    "images_downloaded": 0,
                }
                for url in urls
            ]
        self.request_budget.reset()
        host_image_counts: dict[str, int] = {}
        
        for url in urls:
            logger.info(f"Scraping {url}...")
            
            # Reset stats for each site
            self.session_stats = {
                "pages_visited": 0,
                "images_found": 0,
                "images_downloaded": 0,
                "duplicates_skipped": 0,
                "budget_exhausted": 0,
                "errors": 0
            }
            
            host = (urlparse(url).hostname or "").casefold().rstrip(".")
            if max_images_per_site > 0:
                remaining = max(0, int(max_images_per_site) - host_image_counts.get(host, 0))
                if remaining == 0:
                    results.append({
                        "success": False,
                        "url": url,
                        "error": "The approved per-host image budget was exhausted.",
                        "images_downloaded": 0,
                        "images_found": 0,
                    })
                    continue
            else:
                remaining = 0
            result = await self.scrape_website(
                url,
                remaining,
                _reset_budget=False,
                authorization_confirmed=authorization_confirmed,
            )
            host_image_counts[host] = host_image_counts.get(host, 0) + int(
                result.get("images_downloaded", 0)
            )
            results.append(result)
            
            # Add delay between sites
            await asyncio.sleep(2)
        
        return results
    
    def get_scraped_images(self) -> List[Path]:
        """
        Get list of all scraped images
        
        Returns:
            List of scraped image paths
        """
        scraped_images = []
        
        if SCRAPED_DIR.exists():
            for image_file in SCRAPED_DIR.rglob('*'):
                if image_file.is_file() and is_valid_image_file(image_file):
                    scraped_images.append(image_file)
        
        return sorted(scraped_images)


    async def scrape_website_enhanced(
        self,
        url: str,
        max_images: int = 0,
        crawl_depth: int = 3,
        quality_priority: str = "Highest",
        timeout: int = 30,
        *,
        authorization_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """
        Enhanced website scraping with advanced options
        
        Args:
            url: Website URL to scrape
            max_images: Maximum number of images (0 = unlimited)
            crawl_depth: Maximum crawling depth for subpages
            quality_priority: Image quality priority ("Highest", "Balanced", "Speed")
            timeout: Page timeout in seconds
            
        Returns:
            Enhanced scraping results
        """
        try:
            if not authorization_confirmed:
                return {
                    "success": False,
                    "url": url,
                    "error": "Confirm authorization before collecting images.",
                    "images_downloaded": 0,
                }
            self.request_budget.reset()
            safe, reason = await self._set_approved_host_and_robots(url)
            if not safe:
                return {"success": False, "url": url, "error": reason, "images_downloaded": 0}
            max_images = max(1, min(int(max_images or MAX_IMAGES_PER_SITE), 500))

            # Create output directory
            domain = urlparse(url).netloc.replace('.', '_')
            output_dir = SCRAPED_DIR / domain
            output_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Starting enhanced scraping of {url} (depth: {crawl_depth}, quality: {quality_priority})")
            
            # Setup browser with enhanced settings
            browser, page = await self.setup_browser()
            
            # Set timeout
            page.set_default_timeout(timeout * 1000)
            
            try:
                # Phase 1: Enhanced page discovery
                logger.info("Phase 1: Enhanced page discovery...")
                all_pages = await self.discover_all_pages_enhanced(url, page, crawl_depth)
                
                # Phase 2: Quality-focused image discovery
                logger.info("Phase 2: Quality-focused image discovery...")
                all_image_urls = set()
                
                # Discover from directories first (often highest quality)
                # Directory probing is disabled. Use only linked page images.
                
                # Crawl pages for images with quality priority
                pages_to_crawl = list(all_pages)[:min(50, len(all_pages))]
                
                for i, page_url in enumerate(pages_to_crawl):
                    try:
                        # Check if this is a direct image URL
                        if self.is_direct_image_url(page_url):
                            logger.info(f"Found direct image URL {i+1}/{len(pages_to_crawl)}: {page_url}")
                            all_image_urls.add(page_url)
                            continue
                        
                        logger.info(f"Crawling page {i+1}/{len(pages_to_crawl)}: {page_url}")
                        await page.goto(page_url, wait_until="domcontentloaded")
                        
                        if quality_priority == "Highest":
                            page_images = await self.find_highest_quality_images(page, page_url)
                        else:
                            page_images = await self.find_image_urls(page, page_url)
                        
                        all_image_urls.update(page_images)
                        self.session_stats["pages_visited"] += 1
                        
                        # Small delay
                        await asyncio.sleep(0.5)
                        
                    except Exception as e:
                        logger.error(f"Error crawling page {page_url}: {e}")
                        continue
                
                # Convert to list and apply quality sorting
                image_urls = await self.sort_images_by_quality(list(all_image_urls), quality_priority)
                
                # Apply limit if specified
                if max_images > 0:
                    image_urls = image_urls[:max_images]
                
                self.session_stats["images_found"] = len(image_urls)
                logger.info(f"Found {len(image_urls)} quality-sorted images")
                
                # Phase 3: Enhanced downloading
                logger.info("Phase 3: Enhanced downloading...")
                successful_downloads = await self.download_images_enhanced(
                    image_urls,
                    output_dir,
                    authorization_confirmed=authorization_confirmed,
                )
                
                return {
                    "success": True,
                    "url": url,
                    "output_directory": str(output_dir),
                    "pages_discovered": len(all_pages),
                    "pages_crawled": len(pages_to_crawl),
                    "images_found": len(image_urls),
                    "images_downloaded": successful_downloads,
                    "quality_priority": quality_priority,
                    "crawl_depth": crawl_depth,
                    "stats": self.session_stats.copy()
                }
                
            finally:
                await browser.close()
                
        except Exception as e:
            logger.error(f"Error in enhanced scraping: {e}")
            return {
                "success": False,
                "url": url,
                "error": str(e),
                "stats": self.session_stats.copy()
            }

    async def discover_all_pages_enhanced(self, base_url: str, page: Page, max_depth: int) -> Set[str]:
        """Enhanced page discovery with better depth control"""
        discovered = await self.discover_all_pages(base_url, page)
        
        # Additional discovery methods for enhanced mode
        try:
            # Check robots.txt for additional sitemaps
            robots_url = urljoin(base_url, "/robots.txt")
            async with aiohttp.ClientSession(connector=self._public_connector()) as session:
                try:
                    if not await self._request_is_allowed(robots_url, check_robots=False):
                        return discovered
                    async with session.get(robots_url, timeout=aiohttp.ClientTimeout(total=10), allow_redirects=False) as response:
                        if response.status == 200:
                            robots_content = await response.text()
                            sitemap_urls = re.findall(r'Sitemap:\s*(.+)', robots_content, re.IGNORECASE)
                            for sitemap_url in sitemap_urls:
                                sitemap_pages = await self._parse_sitemap_xml(sitemap_url.strip())
                                discovered.update(sitemap_pages)
                except:
                    pass
                    
        except Exception as e:
            logger.debug(f"Enhanced discovery error: {e}")
        
        return discovered

    async def sort_images_by_quality(self, image_urls: List[str], priority: str) -> List[str]:
        """Sort images by quality based on priority setting"""
        
        if priority == "Speed":
            return image_urls  # No sorting, return as-is for speed
        
        def quality_score(url: str) -> int:
            score = 0
            url_lower = url.lower()
            
            # File size indicators
            if 'original' in url_lower or 'full' in url_lower: score += 100
            if 'large' in url_lower or 'big' in url_lower: score += 80
            if 'medium' in url_lower: score += 40
            if 'small' in url_lower or 'thumb' in url_lower: score -= 50
            
            # Resolution indicators  
            if '2048' in url or '1920' in url or '1080' in url: score += 90
            if '1024' in url or '800' in url: score += 60
            if '400' in url or '300' in url: score += 30
            if '150' in url or '100' in url: score -= 20
            
            # Density indicators
            if '2x' in url or '3x' in url: score += 70
            if '@2x' in url or '@3x' in url: score += 70
            
            # Format preferences (for quality priority)
            if priority == "Highest":
                if url_lower.endswith('.png'): score += 20
                if url_lower.endswith('.webp'): score += 15
                if url_lower.endswith('.jpg') or url_lower.endswith('.jpeg'): score += 10
            
            return score
        
        # Sort by quality score (highest first)
        return sorted(image_urls, key=quality_score, reverse=True)

    async def download_images_enhanced(
        self,
        image_urls: List[str],
        output_dir: Path,
        *,
        authorization_confirmed: bool = False,
    ) -> int:
        """Enhanced image downloading with better progress tracking"""
        if not authorization_confirmed:
            logger.warning("Refused web image download without authorization confirmation")
            return 0
        if not image_urls:
            return 0
            
        successful_downloads = 0
        connector = self._public_connector(limit=15)
        timeout = aiohttp.ClientTimeout(total=300)
        
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            tasks = []
            
            # Create download tasks
            for url in image_urls:
                task = self.download_image(
                    session,
                    url,
                    output_dir,
                    authorization_confirmed=authorization_confirmed,
                )
                tasks.append(task)
            
            # Execute with progress tracking
            completed = 0
            for task in asyncio.as_completed(tasks):
                try:
                    success = await task
                    if success:
                        successful_downloads += 1
                    completed += 1
                    
                    # Log progress every 25 downloads
                    if completed % 25 == 0:
                        logger.info(f"Progress: {successful_downloads}/{completed} downloaded")
                        
                except Exception as e:
                    logger.error(f"Download task failed: {e}")
                    self.session_stats["errors"] += 1
        
        logger.info(f"Enhanced download complete: {successful_downloads}/{len(image_urls)} images")
        return successful_downloads


# Create global instance for use in other modules
advanced_scraper = AdvancedImageScraper()
