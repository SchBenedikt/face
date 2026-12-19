<?php
/**
 * Minimal PHP client for the Face Search HTTP service.
 *
 * Drop it into a Nextcloud app (for example under lib/Service/) and call the
 * service from a controller or background job. Replace BASE_URL with the
 * loopback/service address of `face-search-service` and set API_TOKEN only if
 * FACE_SERVICE_TOKEN is configured on the service.
 */

declare(strict_types=1);

final class FaceSearchClient
{
    public function __construct(
        private string $baseUrl = 'http://127.0.0.1:8000',
        private string $apiToken = '',
    ) {
        $this->baseUrl = rtrim($this->baseUrl, '/');
    }

    private function request(string $method, string $path, ?array $json = null, ?string $filePath = null): array
    {
        $ch = curl_init($this->baseUrl . $path);
        $headers = ['Accept: application/json'];
        if ($this->apiToken !== '') {
            $headers[] = 'Authorization: Bearer ' . $this->apiToken;
        }

        curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
        curl_setopt($ch, CURLOPT_CUSTOMREQUEST, $method);
        curl_setopt($ch, CURLOPT_TIMEOUT, 120);

        if ($filePath !== null) {
            $headers[] = 'Content-Type: multipart/form-data';
            curl_setopt($ch, CURLOPT_POSTFIELDS, [
                'file' => new CURLFile($filePath),
                'limit' => '10',
            ]);
        } elseif ($json !== null) {
            $headers[] = 'Content-Type: application/json';
            curl_setopt($ch, CURLOPT_POSTFIELDS, json_encode($json, JSON_THROW_ON_ERROR));
        }

        curl_setopt($ch, CURLOPT_HTTPHEADER, $headers);
        $body = curl_exec($ch);
        $status = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
        $error = curl_error($ch);
        curl_close($ch);

        if ($body === false) {
            throw new RuntimeException('Face Search request failed: ' . $error);
        }
        $decoded = json_decode($body, true);
        if ($status >= 400) {
            throw new RuntimeException('Face Search HTTP ' . $status . ': ' . $body);
        }
        return is_array($decoded) ? $decoded : [];
    }

    /** Service readiness, model and index counters. */
    public function health(): array
    {
        return $this->request('GET', '/health');
    }

    /** Index images that are readable by the service process (shared volume). */
    public function indexImages(array $paths): array
    {
        return $this->request('POST', '/index/images', ['paths' => array_values($paths)]);
    }

    /** Search an uploaded query photo for similar indexed faces. */
    public function searchByImage(string $imagePath, int $limit = 10, ?float $minSimilarity = null): array
    {
        $fields = ['file' => new CURLFile($imagePath), 'limit' => (string) $limit];
        if ($minSimilarity !== null) {
            $fields['min_similarity'] = (string) $minSimilarity;
        }
        $ch = curl_init($this->baseUrl . '/search/image');
        curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
        curl_setopt($ch, CURLOPT_POST, true);
        curl_setopt($ch, CURLOPT_POSTFIELDS, $fields);
        $headers = ['Accept: application/json'];
        if ($this->apiToken !== '') {
            $headers[] = 'Authorization: Bearer ' . $this->apiToken;
        }
        curl_setopt($ch, CURLOPT_HTTPHEADER, $headers);
        $body = curl_exec($ch);
        $status = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
        curl_close($ch);
        if ($body === false || $status >= 400) {
            throw new RuntimeException('Face Search HTTP ' . $status . ': ' . (string) $body);
        }
        return json_decode($body, true) ?? [];
    }

    /** Unnamed face clusters for a review UI (single faces included). */
    public function faceGroups(float $threshold = 0.35, int $minSize = 1): array
    {
        return $this->request(
            'GET',
            '/faces/groups?threshold=' . rawurlencode((string) $threshold)
            . '&min_size=' . rawurlencode((string) $minSize),
        );
    }

    /** All known people with their face counts. */
    public function persons(): array
    {
        return $this->request('GET', '/persons');
    }

    /** Assign a reviewed name to one face. */
    public function assignName(string $faceId, string $fullName, string $actor = 'nextcloud'): array
    {
        return $this->request(
            'PUT',
            '/faces/' . rawurlencode($faceId) . '/name',
            ['name' => $fullName, 'actor' => $actor],
        );
    }
}
