export function describeApiCacheStatus(cacheHit) {
  if (cacheHit === true) {
    return "Backend cache: hit. This is a cached API response, not a saved-run replay; this response does not establish when its underlying computation ran.";
  }
  if (cacheHit === false) {
    return "Backend cache: miss, as reported by the API. The API response contains no run ID or execution timestamp.";
  }
  return "Backend cache status: unavailable in this response.";
}

export function describeApiResultMode(cacheHit) {
  if (cacheHit === true) return "API result · cache hit; underlying execution time is unavailable";
  if (cacheHit === false) return "API result · cache miss reported";
  return "API result · execution/cache mode unavailable";
}
