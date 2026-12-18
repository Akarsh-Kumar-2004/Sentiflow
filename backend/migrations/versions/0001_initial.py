"""initial schema: searches, articles, predictions, search_articles, full-text index

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "searches",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("keyword", sa.String(200), nullable=False),
        sa.Column("keyword_norm", sa.String(200), nullable=False),
        sa.Column("source", sa.String(20), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("item_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("new_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("sentiment_label", sa.String(20), nullable=False, server_default="NEUTRAL"),
        sa.Column("dominant_emotion", sa.String(20), nullable=False, server_default="NEUTRAL"),
    )
    op.create_index("ix_searches_keyword_norm", "searches", ["keyword_norm"])
    op.create_index("ix_searches_requested_at", "searches", ["requested_at"])

    op.create_table(
        "articles",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("dedupe_key", sa.String(600), nullable=False, unique=True),
        sa.Column("source", sa.String(40), nullable=False),
        sa.Column("author", sa.String(300)),
        sa.Column("title", sa.Text),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("url", sa.Text),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.Column("fetched_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_articles_published_at", "articles", ["published_at"])
    op.execute(
        """
        ALTER TABLE articles ADD COLUMN search_vector tsvector
        GENERATED ALWAYS AS (to_tsvector('english', coalesce(title, '') || ' ' || text)) STORED
        """
    )
    op.execute("CREATE INDEX ix_articles_search_vector ON articles USING GIN (search_vector)")

    op.create_table(
        "predictions",
        sa.Column("article_id", sa.Integer, sa.ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("label", sa.String(20), nullable=False),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("sentiment_value", sa.Float, nullable=False),
        sa.Column("emotion", sa.String(20), nullable=False),
        sa.Column("emotion_score", sa.Float, nullable=False),
        sa.Column("chunks", JSONB),
        sa.Column("model_version", sa.String(120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )

    op.create_table(
        "search_articles",
        sa.Column("search_id", sa.Integer, sa.ForeignKey("searches.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("article_id", sa.Integer, sa.ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True),
    )


def downgrade() -> None:
    op.drop_table("search_articles")
    op.drop_table("predictions")
    op.drop_table("articles")
    op.drop_table("searches")
