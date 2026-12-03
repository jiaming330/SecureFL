"""In-memory defensive checks of the site's required credential and record invariants."""
from collections import Counter
from cryptography.exceptions import InvalidTag
from pq_station import PQCClient,PQCServer,Records,SignatureIdentity,parse,ClientResponse,ServerOffer
from crypto.pqc_identity_channel import AuthenticationError

def refuse(name,exc,operation):
    try: operation()
    except exc:
        print("PASS",name)
        return
    raise AssertionError(name)

def main():
    srv=PQCServer.create("test/job/coordinator")
    c=SignatureIdentity.generate("test/job/site")
    srv.register_client_identity(c.identity_id,c.public_key)
    client=PQCClient(c,srv.identity.public_key)
    offer=parse(srv.create_offer().to_wire_bytes(),ServerOffer)
    refuse("server key pin",AuthenticationError,lambda:PQCClient(c,c.public_key).respond_to_offer(offer))
    response,session=client.respond_to_offer(offer)
    response=parse(response.to_wire_bytes(),ClientResponse)
    refuse("client key pin",AuthenticationError,lambda:srv.accept_response(response,client_signature_public_key=srv.identity.public_key))
    accepted=srv.accept_response(response,client_signature_public_key=c.public_key)
    refuse("one-time offer",AuthenticationError,lambda:srv.accept_response(response,client_signature_public_key=c.public_key))
    tx,rx=Records(session,"job/site",False,Counter()),Records(accepted,"job/site",True,Counter())
    meta=b"round-1"; payload=b"example"
    frame=tx.seal(meta,payload)
    refuse("round metadata integrity",InvalidTag,lambda:rx.open(b"round-2",frame))
    refuse("payload integrity",InvalidTag,lambda:rx.open(meta,frame[:-1]+bytes([frame[-1]^1])))
    refuse("job binding",InvalidTag,lambda:Records(accepted,"different-job/site",True,Counter()).open(meta,frame))
    refuse("direction binding",InvalidTag,lambda:tx.open(meta,frame))
    assert rx.open(meta,frame)==payload
    refuse("duplicate sequence",ValueError,lambda:rx.open(meta,frame))
    second=tx.seal(meta,b"next");third=tx.seal(meta,b"last")
    refuse("out-of-order sequence",ValueError,lambda:rx.open(meta,third))
    assert rx.open(meta,second)==b"next" and rx.open(meta,third)==b"last"
    assert tx.open(meta,rx.seal(meta,b"return"))==b"return"
    print("PASS bidirectional round trip and counter stability")

if __name__=="__main__":main()

