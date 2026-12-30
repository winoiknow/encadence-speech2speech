{
	"subject": {"commonName": {{ toJson .Token.sub }}, "organizationalUnit": "Voice devices"},
	"keyUsage": ["digitalSignature"],
	"extKeyUsage": ["clientAuth"]
}
