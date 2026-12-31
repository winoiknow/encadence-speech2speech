# Device certificates (mTLS)

A device signs in to s2s with a key. If someone copies that key, they can use it from anywhere. With a certificate the device also
has to prove it holds a private key that never leaves it, so a copied key is useless.

It's off by default, and you choose it per model.

## What you need

- The [database](MANAGEMENT.md): certificates don't work with only a models file.
- A [step-ca](https://smallstep.com/docs/step-ca/) server that publishes its revocation list.
- nginx, NPMPlus, Caddy or Traefik in front of s2s. It checks the certificates and passes the result on.

## Set it up

### 1. s2s

1. Put the CA's **root** certificate (all of them in one file, if there are several) in the data volume:

   ```sh
   docker compose cp roots.pem s2s-remote:/data/ca-roots.pem
   ```
2. Add to `.env`, then restart s2s:

   ```sh
   MTLS_PROXY_SECRET=        # openssl rand -hex 32
   CA_URL=https://ca.example.com
   ```

### 2. The reverse proxy

For the address your devices use:

1. Ask for client certificates, but keep them **optional**, and trust the CA's root and intermediate certificates. In nginx:
   `ssl_client_certificate`, `ssl_verify_client optional` and `ssl_verify_depth 2`.
2. Add these lines where that address is passed on to s2s, with the value of `MTLS_PROXY_SECRET`:

   ```nginx
   proxy_set_header X-Client-Proxy  <the secret>;
   proxy_set_header X-Client-Verify $ssl_client_verify;
   proxy_set_header X-Client-Cert   $ssl_client_escaped_cert;
   ```

   In NPMPlus, put them behind the gear next to the redirect of the `/` location, not in the box for the whole server.

   **Caddy** sends the certificate in another form, which s2s also understands. Use `client_auth` with `mode verify_if_given`, and
   `header_up X-Client-Verify SUCCESS` with `header_up X-Client-Cert {http.request.tls.client.certificate_der_base64}`.

   **Traefik** uses its own header. Send `X-Client-Verify: TRAEFIK`, empty `X-Forwarded-Tls-Client-Cert` first so that visitors can't
   make it up, and then add the middleware `passTLSClientCert` with `pem: true`.

   Complete examples: [enCadence's proxy settings](https://github.com/winoiknow/enCadence-voice/tree/main/suite/proxy).

Then connect a device once. `/status` in the management API shows whether the CA answers and whether the proxy is set up right.

### 3. A model

Set `certificates` for the model, through the console or the [management API](MANAGEMENT.md#the-api):

| Value | Who gets in |
|---|---|
| `off` | Any device with a key for this model. Certificates are ignored |
| `optional` | A device without a certificate gets in until it first shows one. After that it always needs it |
| `required` | Only devices with a certificate |

Start with `optional`, so that devices can switch one by one. Leave phone systems and other devices that can't use certificates on a model
that is `off`.

## What ties a device to its certificate

The first certificate used with a key ties the key to the certificate's name (its CN). From then on, only a certificate with that name works,
and connections that came in with the key alone are ended. The name stays the same when a certificate is renewed.

- **A phone** with the voice assistant app uses the certificate it has from the Device Tools Server.
- **`SERVER_API_KEY`** isn't tied to anything, because every device shares it. Give each device its own key.
- **A key that lists several models** follows the setting of the model it asks for. On a model that is `off`, it works alone.

## When something is lost or replaced

| What | Do this |
|---|---|
| A device is lost or stolen | Remove its key, and revoke its certificate at the CA |
| Only the certificate has to go | Revoke it at the CA. s2s reads the list every 30 seconds and ends the conversation |
| A device gets a certificate with another name | Reset it: `DELETE /keys/{id}/certificate`, or `python -m speech_to_speech.management reset-certificate <id>` |

If the CA can't be reached, certificates revoked earlier stay refused, and the others keep working.

## Handing out certificates

Devices without another source, such as room speakers, can get their certificate from s2s:

1. Make a key for asking the CA. It prints a provisioner, a block of JSON without secrets:

   ```sh
   docker compose exec s2s-remote python -m speech_to_speech.management new-ca-key /data/ca-key.json
   ```
2. On the CA, copy [`step-ca/voice-device.tpl`](../step-ca/voice-device.tpl) to `config/templates/certs/x509/`, add the block to
   `authority.provisioners` in `config/ca.json`, and restart it. This provisioner can only make certificates for devices, for 90 days at most.
3. Set `CA_KEY_FILE=/data/ca-key.json` in `.env` and restart s2s.

A device then sends a certificate request without a name to `POST /v1/certificate`, with its key as Bearer token:

```json
{"csr": "-----BEGIN CERTIFICATE REQUEST-----…"}
```

The answer is `{"certificate": "…"}`, the whole chain. To renew, it sends another request while presenting its current certificate. s2s
decides the name (the key's ID) and gives a device at most 5 certificates an hour.

## For people who write clients

- Refused because of the certificate: the connection closes with code 4003 and `certificate_required`, `certificate_mismatch` or
  `certificate_revoked`.
- Accepted with a certificate: `{"type": "s2s.security", "client_certificate": true}` arrives before `session.created`.
