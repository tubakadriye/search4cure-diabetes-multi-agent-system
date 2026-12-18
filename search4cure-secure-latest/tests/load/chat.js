import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter } from 'k6/metrics';

const baseUrl = (__ENV.SEARCH4CURE_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
const origin = __ENV.SEARCH4CURE_ORIGIN || baseUrl;
const cookieName = __ENV.SEARCH4CURE_COOKIE_NAME || 'search4cure_session';
const rateLimited = new Counter('search4cure_rate_limited_requests');

export const options = {
  vus: Number(__ENV.K6_VUS || 2),
  duration: __ENV.K6_DURATION || '1m',
  thresholds: {
    http_req_failed: ['rate<0.10'],
    http_req_duration: ['p(95)<120000'],
  },
};

export function setup() {
  if (!__ENV.SEARCH4CURE_E2E_EMAIL || !__ENV.SEARCH4CURE_E2E_PASSWORD) {
    throw new Error('Set SEARCH4CURE_E2E_EMAIL and SEARCH4CURE_E2E_PASSWORD');
  }
  const response = http.post(
    `${baseUrl}/api/auth/login`,
    JSON.stringify({ email: __ENV.SEARCH4CURE_E2E_EMAIL, password: __ENV.SEARCH4CURE_E2E_PASSWORD }),
    { headers: { 'Content-Type': 'application/json', Origin: origin } },
  );
  check(response, { 'load-test login succeeded': (r) => r.status === 200 });
  if (response.status !== 200) throw new Error(`Load-test login failed: HTTP ${response.status}`);
  const cookie = response.cookies[cookieName]?.[0]?.value;
  if (!cookie) throw new Error(`Expected session cookie ${cookieName} was not returned`);
  return { cookie, csrf: response.json('csrf_token') };
}

export default function (auth) {
  const response = http.post(
    `${baseUrl}/api/chat`,
    JSON.stringify({ query: 'Summarize one indexed diabetes research finding and cite its paper title and page.' }),
    {
      headers: {
        'Content-Type': 'application/json',
        Origin: origin,
        'X-CSRF-Token': auth.csrf,
        Cookie: `${cookieName}=${auth.cookie}`,
      },
      timeout: '180s',
    },
  );
  if (response.status === 429) rateLimited.add(1);
  check(response, {
    'chat completed or was intentionally rate-limited': (r) => r.status === 200 || r.status === 429,
    'successful chat has an answer': (r) => r.status !== 200 || Boolean(r.json('answer')),
  });
  sleep(15); // Stay below the default per-user chat rate limit for a small smoke load.
}
