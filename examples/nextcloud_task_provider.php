<?php

/**
 * Example Nextcloud TaskProcessing provider for face recognition.
 *
 * This is a starting point for a Nextcloud app (Nextcloud 30+) that offers
 * the `recognize:image:facerecognition` task type used by the Recognize app.
 * It sends each input image to the face-search HTTP service's Immich-style
 * `/predict` endpoint and returns the detected face embeddings as a
 * newline-separated list of JSON-encoded vectors, matching the output format
 * of nextcloud/recognize_backend.
 *
 * Register the provider in your app's Application::register():
 *
 *     $context->registerTaskProcessingProvider(Provider::class);
 *
 * Security notes:
 * - The service must be reachable from the Nextcloud PHP process. Keep it on
 *   loopback or a private container network and put TLS/auth in front if it
 *   is not local.
 * - Embeddings are biometric data. This example only returns them to the
 *   requesting Nextcloud task and does not log or persist them.
 * - This example was syntax-checked with PHP, but was not run against a live
 *   Nextcloud server in this repository. Test it in your staging setup.
 */

declare(strict_types=1);

namespace OCA\FaceSearch\TaskProcessing;

use OCP\Files\File;
use OCP\IL10N;
use OCP\TaskProcessing\Exception\ProcessingException;
use OCP\TaskProcessing\ISynchronousProvider;

final class Provider implements ISynchronousProvider
{
    public function __construct(
        private IL10N $l,
        private string $baseUrl = 'http://127.0.0.1:8000',
        private string $apiToken = '',
    ) {
        $this->baseUrl = rtrim($this->baseUrl, '/');
    }

    public function getId(): string
    {
        return 'facesearch:facerecognition';
    }

    public function getName(): string
    {
        return $this->l->t('Face Search face recognition');
    }

    public function getTaskTypeId(): string
    {
        return 'recognize:image:facerecognition';
    }

    public function getExpectedRuntime(): int
    {
        return 120;
    }

    public function getInputShapeDefaults(): array
    {
        return [];
    }

    public function getOptionalInputShape(): array
    {
        return [];
    }

    public function getOptionalInputShapeDefaults(): array
    {
        return [];
    }

    public function getOptionalOutputShape(): array
    {
        return [];
    }

    public function getInputShapeEnumValues(): array
    {
        return [];
    }

    public function getOptionalInputShapeEnumValues(): array
    {
        return [];
    }

    public function getOutputShapeEnumValues(): array
    {
        return [];
    }

    public function getOptionalOutputShapeEnumValues(): array
    {
        return [];
    }

    /**
     * @param array<string, mixed> $input
     * @param callable(float): bool $reportProgress
     * @return array<string, mixed>
     */
    public function process(?string $userId, array $input, callable $reportProgress): array
    {
        $files = $input['input'] ?? [];
        if ($files instanceof File) {
            $files = [$files];
        }
        if (!is_array($files) || $files === []) {
            throw new ProcessingException('No input images were provided.');
        }

        $outputLines = [];
        $total = count($files);
        foreach ($files as $index => $file) {
            if (!$file instanceof File) {
                throw new ProcessingException('Input is not a Nextcloud file object.');
            }
            if (!$reportProgress(($index + 0.1) / $total)) {
                throw new ProcessingException('Task was cancelled.');
            }

            foreach ($this->predictEmbeddings($file->getContent(), $file->getName()) as $embedding) {
                $outputLines[] = $embedding;
            }
            if (!$reportProgress(($index + 1) / $total)) {
                throw new ProcessingException('Task was cancelled.');
            }
        }

        return ['output' => implode("\n", $outputLines)];
    }

    /**
     * Call the Immich-style /predict endpoint and return embedding strings.
     *
     * @return list<string>
     */
    private function predictEmbeddings(string $imageBytes, string $fileName): array
    {
        $entries = json_encode([
            'facial-recognition' => [
                'detection' => ['modelName' => 'buffalo_l'],
                'recognition' => ['modelName' => 'buffalo_l'],
            ],
        ], JSON_THROW_ON_ERROR);

        $temporary = tempnam(sys_get_temp_dir(), 'nc-face-');
        if ($temporary === false) {
            throw new ProcessingException('Could not create a temporary image file.');
        }
        try {
            if (file_put_contents($temporary, $imageBytes) === false) {
                throw new ProcessingException('Could not write the temporary image file.');
            }
            $ch = curl_init($this->baseUrl . '/predict');
            if ($ch === false) {
                throw new ProcessingException('Could not start the HTTP request.');
            }
            $headers = ['Accept: application/json'];
            if ($this->apiToken !== '') {
                $headers[] = 'Authorization: Bearer ' . $this->apiToken;
            }
            curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
            curl_setopt($ch, CURLOPT_POST, true);
            curl_setopt($ch, CURLOPT_TIMEOUT, 120);
            curl_setopt($ch, CURLOPT_HTTPHEADER, $headers);
            curl_setopt($ch, CURLOPT_POSTFIELDS, [
                'entries' => $entries,
                'image' => new CURLFile($temporary, 'application/octet-stream', $fileName),
            ]);
            $body = curl_exec($ch);
            $status = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
            $error = curl_error($ch);
            curl_close($ch);

            if ($body === false) {
                throw new ProcessingException('Face Search request failed: ' . $error);
            }
            if ($status >= 400) {
                throw new ProcessingException('Face Search HTTP ' . $status . ': ' . $body);
            }
            $decoded = json_decode((string) $body, true);
            if (!is_array($decoded)) {
                throw new ProcessingException('Face Search returned invalid JSON.');
            }
            $embeddings = [];
            foreach (($decoded['facial-recognition'] ?? []) as $face) {
                if (is_array($face) && isset($face['embedding']) && is_string($face['embedding'])) {
                    $embeddings[] = $face['embedding'];
                }
            }
            return $embeddings;
        } finally {
            @unlink($temporary);
        }
    }
}
