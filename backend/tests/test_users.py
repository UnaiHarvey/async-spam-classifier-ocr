def test_list_users(client):
    r = client.get("/users")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    assert len(data) == 2
    usernames = [u["username"] for u in data]
    assert "alice" in usernames
    assert "bob" in usernames


def test_get_user(client):
    r = client.get("/users/1")
    assert r.status_code == 200
    data = r.json()
    assert data["username"] == "alice"
    assert data["email"] == "alice@example.com"
    assert "password_hash" not in data


def test_get_user_not_found(client):
    r = client.get("/users/999")
    assert r.status_code == 404


def test_get_user_by_username(client):
    r = client.get("/users/by-username/alice")
    assert r.status_code == 200
    data = r.json()
    assert data["id"] == 1
    assert data["username"] == "alice"
    assert data["email"] == "alice@example.com"


def test_get_user_by_username_not_found(client):
    r = client.get("/users/by-username/nonexistent")
    assert r.status_code == 404


def test_get_user_messages_empty(client):
    r = client.get("/users/1/messages")
    assert r.status_code == 200
    assert r.json() == []


def test_get_user_messages(client, mock_enqueue):
    client.post("/messages", json={"subject": "Hello", "body": "Test body", "user_id": 1})
    r = client.get("/users/1/messages")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["username"] == "alice"
