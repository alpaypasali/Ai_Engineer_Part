from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, StrictStr
import os
import sys
import json
import hashlib
import platform

from pathlib import Path
from decimal import Decimal
from importlib.metadata import version

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator
)

FinancialDecimal = Annotated[
    Decimal,
    Field(allow_inf_nan=False)
]


class ReceiptItem(BaseModel):

    model_config = ConfigDict(extra="forbid")

    name: StrictStr | None = None
    quantity: FinancialDecimal | None = None
    unit_price: FinancialDecimal | None = None
    line_total: FinancialDecimal | None = None
    discount: FinancialDecimal | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):

        if value is not None and not value.strip():
            raise ValueError("Product name cannot be empty")

        return value


class PaymentDetails(BaseModel):

    model_config = ConfigDict(extra="forbid")

    cash_amount: FinancialDecimal | None = None
    change_amount: FinancialDecimal | None = None


class ReceiptDocument(BaseModel):

    model_config = ConfigDict(extra="forbid")

    receipt_date: StrictStr | None = None
    currency: StrictStr | None = None

    items: list[ReceiptItem] = Field(strict=True)

    subtotal: FinancialDecimal | None = None
    tax: FinancialDecimal | None = None
    service_charge: FinancialDecimal | None = None
    discount_total: FinancialDecimal | None = None
    total: FinancialDecimal | None = None

    payment: PaymentDetails = Field(
        default_factory=PaymentDetails
    )