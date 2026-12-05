python -m celery -A app.queue.celery_app worker --loglevel=info --pool=solo --queues=analysis --without-gossip --without-mingle --hostname w1@%h

python main.py

npm run dev

