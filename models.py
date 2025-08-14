from sqlalchemy import (Column, Integer, Float, String,
                        DateTime, ForeignKey, create_engine)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker

Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    id    = Column(Integer, primary_key=True)
    name  = Column(String, nullable=False)
    email = Column(String, unique=True)
    logs        = relationship('Log', back_populates='user')
    predictions = relationship('Prediction', back_populates='user')

class Log(Base):
    __tablename__ = 'logs'
    id                 = Column(Integer, primary_key=True)
    user_id            = Column(Integer, ForeignKey('users.id'), index=True)
    timestamp          = Column(DateTime, index=True)
    hrv                = Column(Float)
    sleep_hours        = Column(Float)
    avg_heart_rate     = Column(Float)
    training_duration  = Column(Float)
    perceived_soreness = Column(Integer)
    RMSSD              = Column(Float)
    SDNN               = Column(Float)
    user               = relationship('User', back_populates='logs')

class Prediction(Base):
    __tablename__ = 'predictions'
    id             = Column(Integer, primary_key=True)
    user_id        = Column(Integer, ForeignKey('users.id'), index=True)
    timestamp      = Column(DateTime, index=True)
    predicted_load = Column(Integer)   # 0–3
    confidence     = Column(Float)
    user_feedback  = Column(Integer)   # 0=Wrong,1=Correct
    user           = relationship('User', back_populates='predictions')

# Create SQLite DB and tables
engine = create_engine('sqlite:///load_mgmt.db')
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)
