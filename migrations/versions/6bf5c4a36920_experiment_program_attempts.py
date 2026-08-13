"""Preserve each implementation attempt for a sealed policy."""

import sqlalchemy as sa
from alembic import op

revision = "6bf5c4a36920"
down_revision = "c4d2ae590400"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("experiment_candidates", sa.Column("attempt", sa.Integer(), nullable=False, server_default=sa.text("1")))
    op.drop_constraint("uq_experiment_candidate_policy", "experiment_candidates", type_="unique")
    op.create_unique_constraint(
        "uq_experiment_candidate_attempt", "experiment_candidates", ["run_id", "policy_revision", "attempt"],
    )
    op.create_check_constraint("ck_experiment_candidate_attempt", "experiment_candidates", "attempt >= 1")


def downgrade() -> None:
    # Reinstating the old unique key deliberately fails if attempts would be lost.
    op.create_unique_constraint(
        "uq_experiment_candidate_policy", "experiment_candidates", ["run_id", "policy_revision"],
    )
    op.drop_constraint("uq_experiment_candidate_attempt", "experiment_candidates", type_="unique")
    op.drop_constraint("ck_experiment_candidate_attempt", "experiment_candidates", type_="check")
    op.drop_column("experiment_candidates", "attempt")
